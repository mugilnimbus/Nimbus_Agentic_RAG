"""Contract tests of Issue 11: each manifest is stored in PostgreSQL as well as MinIO.

PostgreSQL and MinIO are outside services and no database runs in the test suite, so both are
replaced by in-memory fakes. The PostgreSQL fake keeps the rows of nimbus_assets and
nimbus_manifests, commits a connection's writes only when its block ends without an error
(as storage.connections.DataServices.pg does), and cascades a registry delete to the manifest
copy only when the schema declared ON DELETE CASCADE.
"""

from __future__ import annotations

import copy
import json
import re
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from domain.metadata import CanonicalManifest
from storage import MetadataStore
from storage.objects import ObjectNotFound

ASSET_ID = "asset_1"
VERSION_ID = "version_1"
MANIFEST_KEY = f"metadata/{ASSET_ID}/{VERSION_ID}/manifest.json"
STORED_MANIFEST = {"schema_version": "1", "asset_id": ASSET_ID, "version_id": VERSION_ID, "units": [], "source": {}}


# ---------------------------------------------------------------- fakes of outside services


def _plain(value):
    """psycopg wraps JSON values in Jsonb(obj); the fake stores the plain value."""
    value = getattr(value, "obj", value)
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _split_top_level(text: str) -> list[str]:
    parts, depth, current = [], 0, ""
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        if char == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    if current.strip():
        parts.append(current.strip())
    return parts


def _bind(tokens: list[str], params) -> list:
    """Return the bound value of each token: a parameter for a placeholder, None for SQL such as NOW()."""
    values, position = [], 0
    for token in tokens:
        named = re.fullmatch(r"%\((\w+)\)s", token)
        if named:
            values.append(params[named.group(1)])
        elif token == "%s":
            values.append(params[position])
            position += 1
        else:
            values.append(None)
    return values


def _asset_id_param(params):
    if isinstance(params, dict):
        return params.get("asset_id")
    return params[0] if params else None


class Result:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return list(self.rows)


class FakePostgres:
    """Stands in for PostgreSQL, an outside service."""

    def __init__(self, fail_manifest_write: bool = False, events: list | None = None) -> None:
        self.assets: dict[str, dict] = {}
        self.manifests: dict[str, dict] = {}
        self.ddl: list[str] = []
        self.fail_manifest_write = fail_manifest_write
        self.events = events if events is not None else []
        self._lock = threading.Lock()

    @property
    def manifest_table_cascades(self) -> bool:
        return any("nimbus_manifests" in s and "on delete cascade" in s for s in self.ddl)

    def ddl_for(self, table: str) -> str:
        return next((s for s in self.ddl if s.startswith("create table") and table in s), "")

    @contextmanager
    def connect(self):
        with self._lock:
            connection = FakeConnection(self, copy.deepcopy(self.assets), copy.deepcopy(self.manifests))
        yield connection  # an error here leaves the committed rows untouched (rollback)
        with self._lock:
            self.assets, self.manifests = connection.assets, connection.manifests
            self.ddl.extend(connection.ddl)


class FakeCursor:
    def __init__(self, connection: "FakeConnection") -> None:
        self.connection = connection
        self.result = Result([])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, statement, params=None):
        self.result = self.connection.execute(statement, params)
        return self

    def executemany(self, statement, rows):
        for params in rows:
            self.connection.execute(statement, params)

    def fetchone(self):
        return self.result.fetchone()

    def fetchall(self):
        return self.result.fetchall()


class FakeConnection:
    def __init__(self, database: FakePostgres, assets: dict, manifests: dict) -> None:
        self.database = database
        self.assets = assets
        self.manifests = manifests
        self.ddl: list[str] = []

    def cursor(self, *args, **kwargs):
        return FakeCursor(self)

    def execute(self, statement, params=None):
        sql = " ".join(str(statement).split()).lower()
        if sql.startswith(("create", "alter", "drop")):
            self.ddl.append(sql)
            return Result([])
        if sql.startswith("truncate"):
            self.assets.clear()
            if "nimbus_manifests" in sql or self.database.manifest_table_cascades and "cascade" in sql:
                self.manifests.clear()
            return Result([])
        if "nimbus_manifests" in sql:
            return self._manifests(sql, params)
        if re.search(r"\bnimbus_assets\b", sql):
            return self._assets(sql, params)
        return Result([])

    def _insert(self, sql: str, params) -> dict:
        match = re.search(r"insert into \w+\s*\(([^)]*)\)\s*values\s*\((.*)\)", sql.split(" on conflict")[0])
        assert match, f"the fake cannot read this INSERT: {sql}"
        columns = [column.strip() for column in match.group(1).split(",")]
        values = _bind(_split_top_level(match.group(2)), params)
        return {column: _plain(value) for column, value in zip(columns, values) if value is not None}

    def _manifests(self, sql: str, params):
        if sql.startswith("insert"):
            if self.database.fail_manifest_write:
                raise RuntimeError("postgres refused the manifest write")
            row = self._insert(sql, params)
            if row["asset_id"] in self.manifests and "on conflict" in sql and "do nothing" in sql:
                return Result([])
            if row["asset_id"] in self.manifests and "on conflict" not in sql:
                raise RuntimeError("duplicate key value violates unique constraint")
            self.manifests[row["asset_id"]] = {**self.manifests.get(row["asset_id"], {}), **row}
            self.database.events.append(("pg_manifest_write", row["asset_id"]))
            return Result([])
        if sql.startswith("update"):
            if self.database.fail_manifest_write:
                raise RuntimeError("postgres refused the manifest write")
            asset_id = params[-1] if not isinstance(params, dict) else params["asset_id"]
            if asset_id in self.manifests and params:
                self.manifests[asset_id]["manifest"] = _plain(params[0] if not isinstance(params, dict) else params.get("manifest"))
            return Result([])
        if sql.startswith("delete"):
            self.manifests.pop(_asset_id_param(params), None)
            self.database.events.append(("pg_delete", "nimbus_manifests"))
            return Result([])
        if sql.startswith("select"):
            if "where" not in sql:
                return Result([dict(row) for row in self.manifests.values()])
            asset_id = _asset_id_param(params)
            manifest = self.manifests.get(asset_id)
            asset = self.assets.get(asset_id)
            if manifest is None:
                return Result([{**asset, "manifest": None}] if asset and "left join" in sql else [])
            return Result([{**(asset or {}), **manifest}])
        return Result([])

    def _assets(self, sql: str, params):
        if sql.startswith("insert"):
            row = self._insert(sql, params)
            self.assets[row["asset_id"]] = {**self.assets.get(row["asset_id"], {}), **row}
            return Result([])
        if sql.startswith("update"):
            assignments = re.search(r"set (.*) where", sql).group(1)
            tokens = [part.split("=", 1) for part in _split_top_level(assignments)]
            values = _bind([value.strip() for _name, value in tokens] + ["%s"], params)
            asset_id = values[-1]
            if asset_id in self.assets:
                for (name, _value), bound in zip(tokens, values):
                    if bound is not None:
                        self.assets[asset_id][name.strip()] = _plain(bound)
            return Result([])
        if sql.startswith("delete"):
            asset_id = _asset_id_param(params)
            self.assets.pop(asset_id, None)
            if self.database.manifest_table_cascades:
                self.manifests.pop(asset_id, None)
            self.database.events.append(("pg_delete", "nimbus_assets"))
            return Result([])
        if sql.startswith("select"):
            if "where" in sql:
                row = self.assets.get(_asset_id_param(params))
                return Result([dict(row)] if row else [])
            return Result([dict(row) for row in self.assets.values()])
        return Result([])


class FakeFileStore:
    """Stands in for MinIO, an outside service. Keys in `failing` refuse writes."""

    bucket = "bucket"

    def __init__(self, objects: dict[str, bytes] | None = None, failing: set[str] | None = None,
                 fail_all_writes: bool = False, events: list | None = None) -> None:
        self.objects = dict(objects or {})
        self.failing = failing or set()
        self.fail_all_writes = fail_all_writes
        self.events = events if events is not None else []
        self.writes: list[str] = []

    def put_at(self, key: str, data: bytes, content_type: str | None = None) -> str:
        self.writes.append(key)
        if self.fail_all_writes or key in self.failing:
            raise RuntimeError("minio dropped the write")
        self.objects[key] = bytes(data)
        return key

    def get(self, key: str) -> tuple[bytes, str]:
        if key not in self.objects:
            raise ObjectNotFound(self.bucket, key)
        return self.objects[key], "application/json"

    def exists(self, key: str) -> bool:
        return key in self.objects

    def delete(self, key: str) -> None:
        self.events.append(("object_delete", key))
        self.objects.pop(key, None)


class Session:
    def run(self, *args, **kwargs):
        return SimpleNamespace(consume=lambda: None, single=lambda: None)


def store(database: FakePostgres, files: FakeFileStore) -> MetadataStore:
    """A MetadataStore whose PostgreSQL and MinIO are the fakes; Qdrant and Neo4j do nothing."""
    metadata = MetadataStore.__new__(MetadataStore)
    metadata.services = SimpleNamespace(
        pg=database.connect,
        neo4j_session=lambda: _session(),
        record_database_interaction=lambda *args, **kwargs: None,
    )
    metadata.file_store = files
    metadata.metadata_vectors = SimpleNamespace(delete_asset=lambda asset_id: None, upsert=lambda items: 0)
    metadata.detail_vectors = SimpleNamespace(delete_asset=lambda asset_id: None)
    metadata.graph_asset_label = "NimbusAsset"
    metadata.graph_metadata_label = "MetadataUnit"
    metadata.graph_detail_label = "DetailUnit"
    metadata._persist_graph = lambda manifest: None
    metadata._persist_metadata_vectors = lambda units: None
    metadata._initialize_graph = lambda: None
    return metadata


@contextmanager
def _session():
    yield Session()


def canonical() -> CanonicalManifest:
    return CanonicalManifest(
        asset_id=ASSET_ID, version_id=VERSION_ID, chunking_strategy="paragraph", name="doc.md",
        source={"minio_key": "uploads/doc.md", "checksum": "abc"}, security={}, extraction={}, units=[],
    )


def registered(database: FakePostgres, manifest_key: str = MANIFEST_KEY) -> None:
    database.assets[ASSET_ID] = {
        "asset_id": ASSET_ID, "version_id": VERSION_ID, "name": "doc.md", "chunking_strategy": "paragraph",
        "databases": ["sql"], "original_key": "uploads/doc.md", "manifest_key": manifest_key, "checksum": "abc",
        "unit_count": 0,
    }


def with_postgres_copy(database: FakePostgres) -> None:
    registered(database)
    database.manifests[ASSET_ID] = {"asset_id": ASSET_ID, "version_id": VERSION_ID, "manifest": STORED_MANIFEST}


# ---------------------------------------------------------------- rule 1: schema and write


def test_schema_creates_the_manifest_table_tied_to_the_asset_registry():
    # Rule 1: nimbus_manifests(asset_id PK REFERENCES nimbus_assets ON DELETE CASCADE, version_id, manifest JSONB)
    database = FakePostgres()
    store(database, FakeFileStore()).initialize()
    ddl = database.ddl_for("nimbus_manifests")
    assert ddl, "initialize() created no nimbus_manifests table"
    assert re.search(r"asset_id text primary key references nimbus_assets", ddl), ddl
    assert "on delete cascade" in ddl, ddl
    assert re.search(r"version_id text not null", ddl), ddl
    assert re.search(r"manifest jsonb not null", ddl), ddl
    assert "updated_at timestamptz" in ddl, ddl


def test_persisted_manifest_is_copied_to_postgres_and_to_minio():
    # Rule 1: the PostgreSQL copy is written with the registry row, and the MinIO copy is still written
    database, files = FakePostgres(), FakeFileStore()
    manifest = store(database, files).persist(canonical())
    expected = json.loads(manifest.to_json())
    assert ASSET_ID in database.manifests, "no PostgreSQL copy of the manifest was committed"
    assert database.manifests[ASSET_ID]["version_id"] == VERSION_ID
    assert database.manifests[ASSET_ID]["manifest"] == expected
    assert json.loads(files.objects[MANIFEST_KEY]) == expected
    assert database.assets[ASSET_ID]["manifest_key"] == MANIFEST_KEY


def test_failed_postgres_manifest_write_fails_the_ingestion_without_a_half_state():
    # Rule 1: a failed PostgreSQL write fails the ingestion; the registry never shows a finished asset
    # whose manifest has no PostgreSQL copy
    database, files = FakePostgres(fail_manifest_write=True), FakeFileStore()
    with pytest.raises(Exception):
        store(database, files).persist(canonical())
    assert ASSET_ID not in database.manifests
    finished = database.assets.get(ASSET_ID, {}).get("manifest_key")
    assert not finished, f"the registry points at {finished!r} although no PostgreSQL copy exists"


def test_failed_minio_write_after_postgres_commit_keeps_the_asset_readable():
    # Rule 1: a failed MinIO write after PostgreSQL commits is not an ingestion failure
    database, files = FakePostgres(), FakeFileStore(fail_all_writes=True)
    metadata = store(database, files)
    manifest = metadata.persist(canonical())
    assert MANIFEST_KEY in files.writes, "the MinIO copy was never attempted"
    assert metadata.manifest(ASSET_ID) == json.loads(manifest.to_json())


# ---------------------------------------------------------------- rule 2: read with fallback


def test_lost_minio_manifest_is_read_from_postgres_and_written_back():
    # Rule 2: ObjectNotFound in MinIO -> return the PostgreSQL copy and write it back to MinIO
    database, files = FakePostgres(), FakeFileStore()
    with_postgres_copy(database)
    assert store(database, files).manifest(ASSET_ID) == STORED_MANIFEST
    assert json.loads(files.objects[MANIFEST_KEY]) == STORED_MANIFEST


def test_failed_write_back_still_returns_the_postgres_manifest():
    # Rule 2: the write-back to MinIO is best effort
    database, files = FakePostgres(), FakeFileStore(fail_all_writes=True)
    with_postgres_copy(database)
    assert store(database, files).manifest(ASSET_ID) == STORED_MANIFEST


def test_manifest_missing_from_both_stores_still_raises_and_cannot_be_restored():
    # Rules 2 and 3: no copy anywhere -> ObjectNotFound as today, and restore_manifest reports False
    database, files = FakePostgres(), FakeFileStore()
    registered(database)
    metadata = store(database, files)
    with pytest.raises(ObjectNotFound):
        metadata.manifest(ASSET_ID)
    assert metadata.restore_manifest(ASSET_ID) is False
    assert files.objects == {}


# ---------------------------------------------------------------- rule 3: restore_manifest


def test_restore_manifest_copies_the_postgres_manifest_to_minio():
    # Rule 3: True when restored, and the MinIO key holds the PostgreSQL copy
    database, files = FakePostgres(), FakeFileStore()
    with_postgres_copy(database)
    assert store(database, files).restore_manifest(ASSET_ID) is True
    assert json.loads(files.objects[MANIFEST_KEY]) == STORED_MANIFEST


# ---------------------------------------------------------------- rule 4: app repair


DOC = {"name": "doc.md", "chunking_strategy": "paragraph", "databases": ["sql"]}


def repair_app(restorable: set[str], failing: set[str] = frozenset()):
    from application.service import NimbusApplication

    app = NimbusApplication.__new__(NimbusApplication)
    app.queued, app.logs, app.rechecks, app.restore_calls = [], [], [], []

    def restore_manifest(asset_id):
        app.restore_calls.append(asset_id)
        if asset_id in failing:
            raise RuntimeError("minio down")
        return asset_id in restorable

    app.metadata_store = SimpleNamespace(asset={"a1": DOC, "a2": DOC}.get, restore_manifest=restore_manifest,
                                         original_for_asset=lambda asset_id: (b"hello", "text/markdown"))
    app.runtime = SimpleNamespace(log=lambda *a, **k: app.logs.append(a))
    app.pipeline = SimpleNamespace(status=lambda found: {"embedding_pending": False})
    app.queue_ingest = lambda payload: app.queued.append(payload) or len(app.queued)
    app.rechecked = threading.Event()
    app.jobs = SimpleNamespace(job=lambda job_id: {"status": "complete"})
    app.integrity = SimpleNamespace(run=lambda notify=True: app.rechecks.append(notify) or app.rechecked.set())
    return app


def lost(*asset_ids):
    from application.integrity import MANIFEST_MISSING, IntegrityIssue, IntegrityReport

    return IntegrityReport("complete", 1.0, len(asset_ids),
                           tuple(IntegrityIssue(asset_id, "main", MANIFEST_MISSING) for asset_id in asset_ids))


def test_lost_minio_manifest_is_restored_from_postgres_without_a_job():
    # Rule 4: a restored asset logs manifest_restored, starts no job, and the re-check runs once
    app = repair_app(restorable={"a1"})
    assert app._repair_from_originals(lost("a1")) == []
    assert app.restore_calls == ["a1"] and app.queued == []
    assert any(entry[2] == "manifest_restored" for entry in app.logs), app.logs
    assert app.rechecked.wait(5) and app.rechecks == [False]


def test_manifest_without_a_postgres_copy_is_still_ingested_again():
    # Rule 4: only when restore_manifest returns False is a re-ingestion queued
    app = repair_app(restorable=set())
    assert app._repair_from_originals(lost("a1")) == [1]
    assert app.restore_calls == ["a1"]
    assert app.queued == [{"repair_asset_id": "a1", "name": "doc.md", "chunking_strategy": "paragraph", "databases": ["sql"]}]
    assert not any(entry[2] == "manifest_restored" for entry in app.logs)


def test_mixed_repair_restores_one_queues_the_other_and_rechecks_once():
    # Rule 4: restore first, queue only the rest, and the re-check still runs once at the end
    app = repair_app(restorable={"a1"})
    assert app._repair_from_originals(lost("a1", "a2")) == [1]
    assert app.restore_calls == ["a1", "a2"]
    assert [payload["repair_asset_id"] for payload in app.queued] == ["a2"]
    assert app.rechecked.wait(5)
    threading.Event().wait(0.2)  # a second re-check would arrive in this window
    assert app.rechecks == [False]


def test_restore_error_for_one_asset_does_not_stop_the_others():
    # Rule 4: one asset's failure must not stop the others (as for a failed queue)
    app = repair_app(restorable={"a2"}, failing={"a1"})
    app._repair_from_originals(lost("a1", "a2"))
    assert "a2" in app.restore_calls
    assert not any(payload["repair_asset_id"] == "a2" for payload in app.queued)
    assert any(entry[2] == "manifest_restored" for entry in app.logs)


# ---------------------------------------------------------------- rule 5: delete


def test_deleted_asset_leaves_no_postgres_manifest_copy():
    # Rule 5: deleting an asset removes the PostgreSQL copy (by cascade or explicitly)
    database, files = FakePostgres(), FakeFileStore()
    metadata = store(database, files)
    metadata.initialize()
    with_postgres_copy(database)
    metadata.delete_asset(ASSET_ID)
    assert ASSET_ID not in database.assets
    assert ASSET_ID not in database.manifests, "the PostgreSQL manifest copy outlived its asset"


def test_app_delete_removes_objects_before_the_registry_and_the_postgres_copy():
    # Rule 5: objects first, then metadata, so a failed object delete leaves the asset visible
    from application.service import NimbusApplication

    events: list = []
    database = FakePostgres(events=events)
    files = FakeFileStore(objects={MANIFEST_KEY: b"{}", "uploads/doc.md": b"hello"}, events=events)
    metadata = store(database, files)
    metadata.initialize()
    with_postgres_copy(database)
    app = NimbusApplication.__new__(NimbusApplication)
    app.metadata_store, app.file_store = metadata, files
    app.pipeline = SimpleNamespace(invalidate=lambda *args: None)
    app.runtime = SimpleNamespace(log=lambda *args, **kwargs: None)
    app.delete_asset(ASSET_ID)
    kinds = [kind for kind, _ in events]
    assert kinds.index("pg_delete") > max(i for i, kind in enumerate(kinds) if kind == "object_delete"), events
    assert ASSET_ID not in database.manifests


# ---------------------------------------------------------------- review follow-ups


def test_restores_run_while_an_embedding_waits_for_reindex_and_only_reingestions_are_deferred():
    app = repair_app(restorable={"a1"})
    app.pipeline = SimpleNamespace(status=lambda found: {"embedding_pending": True})
    assert app._repair_from_originals(lost("a1", "a2")) == []
    assert app.restore_calls == ["a1", "a2"]
    assert app.queued == []
    assert any(entry[2] == "manifest_restored" for entry in app.logs)
    assert any(entry[2] == "repair_deferred" for entry in app.logs)
    assert app.rechecked.wait(5)


def test_asset_whose_restore_raised_is_queued_for_reingestion():
    app = repair_app(restorable=set(), failing={"a1"})
    assert app._repair_from_originals(lost("a1")) == [1]
    assert [payload["repair_asset_id"] for payload in app.queued] == ["a1"]


def test_second_persist_with_a_new_version_updates_the_manifest_row():
    database, files = FakePostgres(), FakeFileStore()
    metadata = store(database, files)
    metadata.initialize()
    metadata.persist(canonical())
    second = canonical()
    second.version_id = "version_2"
    metadata.persist(second)
    assert database.manifests[ASSET_ID]["version_id"] == "version_2"
    assert database.manifests[ASSET_ID]["manifest"]["version_id"] == "version_2"


def test_truncate_follows_the_cascade_only_when_the_schema_declares_it():
    database = FakePostgres()
    with_postgres_copy(database)
    with database.connect() as connection:
        connection.execute("TRUNCATE nimbus_assets CASCADE")
    assert database.manifests, "no cascade was declared, so the manifest row must remain"
    store(database, FakeFileStore()).initialize()
    with database.connect() as connection:
        connection.execute("TRUNCATE nimbus_assets CASCADE")
    assert not database.manifests


def test_backfill_copies_only_missing_rows_and_skips_a_manifest_missing_from_minio():
    database = FakePostgres()
    other = {**STORED_MANIFEST, "asset_id": "a2", "version_id": "v2"}
    for asset_id, version in (("asset_1", "version_1"), ("a2", "v2"), ("a3", "v3")):
        database.assets[asset_id] = {
            "asset_id": asset_id, "version_id": version, "name": "n", "chunking_strategy": "paragraph",
            "databases": ["sql"], "original_key": "o", "manifest_key": f"metadata/{asset_id}/{version}/manifest.json",
            "checksum": "c", "unit_count": 0,
        }
    database.manifests["a2"] = {"asset_id": "a2", "version_id": "v2", "manifest": {"kept": True}}
    files = FakeFileStore(objects={
        MANIFEST_KEY: json.dumps(STORED_MANIFEST).encode(),
        "metadata/a2/v2/manifest.json": json.dumps(other).encode(),
    })
    assert store(database, files).backfill_manifest_copies() == 1
    assert database.manifests["asset_1"]["manifest"] == STORED_MANIFEST
    assert database.manifests["a2"]["manifest"] == {"kept": True}
    assert "a3" not in database.manifests


def test_failed_minio_write_is_a_timeline_warning_and_the_ingestion_succeeds():
    database, files = FakePostgres(), FakeFileStore(fail_all_writes=True)
    steps: list[tuple] = []
    store(database, files).persist(canonical(), timeline=lambda name, ms, **kw: steps.append((name, kw)))
    name, kw = next(step for step in steps if step[0] == "manifest_store")
    assert kw["status"] == "warning"
    assert "minio dropped the write" in kw["metadata"]["error"]
