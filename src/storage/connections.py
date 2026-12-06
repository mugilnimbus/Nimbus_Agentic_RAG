"""Connections for the canonical Nimbus data platform."""

import os
import threading
import time
from collections import Counter
from contextlib import contextmanager
from typing import Callable

import httpx
import psycopg
from minio import Minio
from neo4j import GraphDatabase
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import DictRow, dict_row


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


def postgres_database_name(dsn: str) -> str:
    return str(conninfo_to_dict(dsn).get("dbname") or "")


def replace_postgres_database(dsn: str, database: str) -> str:
    values = conninfo_to_dict(dsn)
    values["dbname"] = database
    return make_conninfo("", **values)


def ensure_postgres_database(source_dsn: str, target_dsn: str) -> None:
    """Create the isolated target database through the same PostgreSQL container."""
    database = postgres_database_name(target_dsn)
    if not database:
        raise ValueError("Evaluation PostgreSQL URL must name a database.")
    admin_dsn = replace_postgres_database(source_dsn, "postgres")
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=10) as connection:
        exists = connection.execute(
            "SELECT 1 FROM pg_database WHERE datname=%s", (database,)
        ).fetchone()
        if not exists:
            connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))


def _operation_name(statement) -> str:
    text = str(statement or "").strip()
    return (text.split(None, 1)[0].lower() if text else "query")[:40]


class _TrackedCursor:
    def __init__(self, cursor, operations: Counter) -> None:
        self._cursor = cursor
        self._operations = operations

    def execute(self, statement, parameters=None):
        self._operations[_operation_name(statement)] += 1
        return self._cursor.execute(statement, parameters)

    def executemany(self, statement, parameters):
        self._operations[f"{_operation_name(statement)}_many"] += 1
        return self._cursor.executemany(statement, parameters)

    def __enter__(self):
        self._cursor.__enter__()
        return self

    def __exit__(self, exc_type, exc, traceback):
        return self._cursor.__exit__(exc_type, exc, traceback)

    def __getattr__(self, name):
        return getattr(self._cursor, name)


class _TrackedPostgresConnection:
    def __init__(self, connection) -> None:
        self._connection = connection
        self.operations: Counter = Counter()

    def execute(self, statement, parameters=None):
        self.operations[_operation_name(statement)] += 1
        return self._connection.execute(statement, parameters)

    def cursor(self, *args, **kwargs):
        return _TrackedCursor(
            self._connection.cursor(*args, **kwargs), self.operations
        )

    def __getattr__(self, name):
        return getattr(self._connection, name)


class _TrackedNeo4jSession:
    def __init__(self, session) -> None:
        self._session = session
        self.operations: Counter = Counter()

    def run(self, statement, *args, **kwargs):
        self.operations[_operation_name(statement)] += 1
        return self._session.run(statement, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._session, name)


# Retrieval runs up to 8 store calls in parallel; more idle connections than that would only wait.
PG_IDLE_CONNECTIONS = 8
PG_IDLE_SECONDS = 60.0  # an idle connection older than this is closed, not reused


class DataServices:
    def __init__(
        self,
        *,
        pg_dsn: str | None = None,
        minio_bucket: str | None = None,
        qdrant_metadata_collection: str | None = None,
        qdrant_detail_collection: str | None = None,
        graph_label_prefix: str = "",
        namespace: str = "primary",
    ) -> None:
        self.namespace = namespace
        self.pg_dsn = pg_dsn or _env(
            "POSTGRES_URL", "postgresql://nimbus:nimbus@127.0.0.1:5432/nimbus"
        )
        self.neo4j_url = _env("NEO4J_URL", "bolt://127.0.0.1:7687")
        self.neo4j_user = _env("NEO4J_USER", "neo4j")
        self.neo4j_password = _env("NEO4J_PASSWORD", "nimbus-password")
        self.qdrant_url = _env("QDRANT_URL", "http://127.0.0.1:6390")
        self.qdrant_metadata_collection = qdrant_metadata_collection or _env(
            "QDRANT_METADATA_COLLECTION", "nimbus_metadata"
        )
        self.qdrant_detail_collection = qdrant_detail_collection or _env(
            "QDRANT_DETAIL_COLLECTION", "nimbus_details"
        )
        self.graph_label_prefix = graph_label_prefix
        self.minio_endpoint = _env("MINIO_ENDPOINT", "127.0.0.1:9000")
        self.minio_access_key = _env("MINIO_ACCESS_KEY", "nimbus")
        self.minio_secret_key = _env("MINIO_SECRET_KEY", "nimbus-password")
        self.minio_bucket = minio_bucket or _env("MINIO_BUCKET", "nimbus-files")
        self.minio_secure = _env("MINIO_SECURE", "0") not in {"0", "false", "False", ""}
        self._neo4j_driver = None
        self._minio_client: Minio | None = None
        self._interaction_sink: Callable[..., object] | None = None
        # Idle PostgreSQL connections kept for the next pg() call. Opening one cost about 4 ms, and a retrieval
        # opened several (one for each asset lookup).
        self._pg_idle: list[tuple[psycopg.Connection[DictRow], float]] = []  # (connection, monotonic release time)
        self._pg_idle_lock = threading.Lock()

    @classmethod
    def evaluation(cls) -> "DataServices":
        primary_dsn = _env(
            "POSTGRES_URL", "postgresql://nimbus:nimbus@127.0.0.1:5432/nimbus"
        )
        evaluation_dsn = _env(
            "EVAL_POSTGRES_URL", replace_postgres_database(primary_dsn, "nimbus_eval")
        )
        ensure_postgres_database(primary_dsn, evaluation_dsn)
        return cls(
            pg_dsn=evaluation_dsn,
            minio_bucket=_env("EVAL_MINIO_BUCKET", "nimbus-eval-files"),
            qdrant_metadata_collection=_env(
                "EVAL_QDRANT_METADATA_COLLECTION", "nimbus_eval_metadata"
            ),
            qdrant_detail_collection=_env(
                "EVAL_QDRANT_DETAIL_COLLECTION", "nimbus_eval_details"
            ),
            graph_label_prefix=_env("EVAL_NEO4J_LABEL_PREFIX", "Eval"),
            namespace="evaluation",
        )

    @contextmanager
    def pg(self):
        started = time.perf_counter()
        status = "success"
        connection = self._pg_acquire()
        tracked = _TrackedPostgresConnection(connection)
        try:
            yield tracked
            connection.commit()
        except Exception:
            status = "error"
            connection.rollback()
            raise
        finally:
            self._pg_release(connection, reuse=status == "success")
            self.record_database_interaction(
                "postgres",
                "transaction",
                (time.perf_counter() - started) * 1000,
                status,
                {
                    "database": postgres_database_name(self.pg_dsn),
                    "namespace": self.namespace,
                    "query_count": sum(tracked.operations.values()),
                    "operations": dict(tracked.operations),
                },
            )

    def _pg_acquire(self) -> psycopg.Connection[DictRow]:
        """An idle connection that still answers, or a new one."""
        while True:
            with self._pg_idle_lock:
                connection, released = self._pg_idle.pop() if self._pg_idle else (None, 0.0)
            if connection is None:
                return psycopg.connect(self.pg_dsn, row_factory=dict_row, connect_timeout=10)
            if time.monotonic() - released > PG_IDLE_SECONDS:
                # A long-idle socket may be half open (the server vanished without a reset), and a ping on it
                # could wait for the TCP retransmit timeout; a new connection fails within connect_timeout.
                connection.close()
                continue
            try:
                connection.execute("SELECT 1")
                connection.rollback()
                return connection
            except psycopg.Error:  # The server closed it, for example after a restart.
                connection.close()

    def _pg_release(self, connection: psycopg.Connection[DictRow], *, reuse: bool) -> None:
        """Keeps a clean connection for the next call; closes a failed, busy, or surplus one."""
        idle = psycopg.pq.TransactionStatus.IDLE
        if reuse and not connection.closed and connection.info.transaction_status == idle:
            with self._pg_idle_lock:
                if len(self._pg_idle) < PG_IDLE_CONNECTIONS:
                    self._pg_idle.append((connection, time.monotonic()))
                    return
        connection.close()

    def neo4j(self):
        if self._neo4j_driver is None:
            self._neo4j_driver = GraphDatabase.driver(
                self.neo4j_url, auth=(self.neo4j_user, self.neo4j_password),
                connection_timeout=10.0, connection_acquisition_timeout=30.0, max_transaction_retry_time=15.0,
            )
        return self._neo4j_driver

    @contextmanager
    def neo4j_session(self):
        started = time.perf_counter()
        status = "success"
        session = self.neo4j().session()
        tracked = _TrackedNeo4jSession(session)
        try:
            yield tracked
        except Exception:
            status = "error"
            raise
        finally:
            session.close()
            self.record_database_interaction(
                "neo4j",
                "session",
                (time.perf_counter() - started) * 1000,
                status,
                {
                    "namespace": self.namespace,
                    "query_count": sum(tracked.operations.values()),
                    "operations": dict(tracked.operations),
                    "label_prefix": self.graph_label_prefix,
                },
            )

    def set_interaction_sink(self, sink: Callable[..., object] | None) -> None:
        self._interaction_sink = sink

    def record_database_interaction(
        self,
        database: str,
        operation: str,
        duration_ms: float,
        status: str,
        context: dict | None = None,
        *,
        source_component: str = "storage",
    ) -> None:
        if not self._interaction_sink:
            return
        try:
            self._interaction_sink(
                category="database",
                subcategory=database,
                source_component=source_component,
                target_component=f"{database}:{self.namespace}",
                event=operation,
                message=f"{database} {operation} {status}",
                duration_ms=duration_ms,
                status=status,
                context=context or {},
            )
        except Exception:
            pass

    def minio(self) -> Minio:
        if self._minio_client is None:
            self._minio_client = Minio(
                self.minio_endpoint,
                access_key=self.minio_access_key,
                secret_key=self.minio_secret_key,
                secure=self.minio_secure,
            )
        return self._minio_client

    def ensure_bucket(self) -> None:
        started = time.perf_counter()
        status = "success"
        client = self.minio()
        try:
            if not client.bucket_exists(self.minio_bucket):
                client.make_bucket(self.minio_bucket)
        except Exception:
            status = "error"
            raise
        finally:
            self.record_database_interaction(
                "minio",
                "ensure_bucket",
                (time.perf_counter() - started) * 1000,
                status,
                {"bucket": self.minio_bucket, "namespace": self.namespace},
                source_component="file_store",
            )

    def status(self) -> dict:
        return {
            "postgres": self._postgres_status(),
            "neo4j": self._neo4j_status(),
            "minio": self._minio_status(),
            "qdrant": self._qdrant_status(),
        }

    def _qdrant_status(self) -> dict:
        """Qdrant answers its readiness probe. Collections are created later, by the stores."""
        try:
            with httpx.Client(timeout=httpx.Timeout(3.0, connect=1.0), trust_env=False) as client:
                response = client.get(f"{self.qdrant_url.rstrip('/')}/readyz")
            if response.is_success:
                return {"status": "ready", "url": self.qdrant_url}
            return {"status": "unavailable", "url": self.qdrant_url, "error": f"HTTP {response.status_code}"}
        except Exception as exc:
            return {"status": "unavailable", "url": self.qdrant_url, "error": str(exc)}

    def check(self) -> None:
        statuses = self.status()
        down = [name for name, info in statuses.items() if info.get("status") != "ready"]
        if down:
            detail = "; ".join(f"{name}: {statuses[name].get('error', 'unavailable')}" for name in down)
            raise RuntimeError(f"Required data services are unavailable: {', '.join(down)}. {detail}")

    def _postgres_status(self) -> dict:
        try:
            with self.pg() as connection:
                version = connection.execute("SELECT version()").fetchone()["version"]
            values = conninfo_to_dict(self.pg_dsn)
            host = str(values.get("host") or "127.0.0.1")
            port = str(values.get("port") or "5432")
            return {
                "status": "ready",
                "url": f"{host}:{port}/{values.get('dbname') or ''}",
                "database": postgres_database_name(self.pg_dsn),
                "version": version.split(" ")[1],
            }
        except Exception as exc:
            return {"status": "unavailable", "error": str(exc)}

    def _neo4j_status(self) -> dict:
        try:
            self.neo4j().verify_connectivity()
            return {"status": "ready", "url": self.neo4j_url}
        except Exception as exc:
            return {"status": "unavailable", "error": str(exc)}

    def _minio_status(self) -> dict:
        try:
            self.ensure_bucket()
            return {"status": "ready", "endpoint": self.minio_endpoint, "bucket": self.minio_bucket}
        except Exception as exc:
            return {"status": "unavailable", "error": str(exc)}

    def close(self) -> None:
        with self._pg_idle_lock:
            idle, self._pg_idle = self._pg_idle, []
        for connection, _ in idle:
            connection.close()
        if self._neo4j_driver is not None:
            self._neo4j_driver.close()
