"""The performance pass of 2026-12-04: each kept change, and the behaviour it must not change."""

from __future__ import annotations

import sqlite3
import threading
import time

import psycopg
import pytest

from connections import ModelConnection, ModelConnections, ModelRef, SqliteConnectionStore, StructuredOutputMethod
from connections.application import EndpointUnavailable, StructuredOutputFailed
from connections.infrastructure import OpenAICompatibleEndpoint
from storage.connections import PG_IDLE_CONNECTIONS, PG_IDLE_SECONDS, DataServices
from storage.runtime import RuntimeStore

# -- runtime SQLite store --------------------------------------------------------


def test_runtime_store_connections_sync_normally(tmp_path):
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    with store.connect() as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert connection.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
    store.close()


def test_runtime_store_keeps_the_write_ahead_log_between_calls(tmp_path):
    # Live 2026-12-04: the last close of a WAL database checkpointed and synced the file, about 9 ms per write.
    path = tmp_path / "runtime.sqlite"
    store = RuntimeStore(path)
    store.log("info", "test", "event", "one line")
    assert (tmp_path / "runtime.sqlite-wal").exists()
    store.close()


def test_runtime_store_writes_are_visible_to_a_new_connection(tmp_path):
    path = tmp_path / "runtime.sqlite"
    store = RuntimeStore(path)
    log_id = store.log("info", "test", "event", "kept line")
    other = sqlite3.connect(path)
    assert other.execute("SELECT message FROM logs WHERE id=?", (log_id,)).fetchone()[0] == "kept line"
    other.close()
    store.close()
    store.close()  # a second close is harmless


# -- PostgreSQL connection reuse -------------------------------------------------


class FakePgConnection:
    def __init__(self, fail_ping: bool = False) -> None:
        self.closed = False
        self.fail_ping = fail_ping
        self.statements: list[str] = []
        self.commits = 0
        self.rollbacks = 0
        self.info = type("Info", (), {"transaction_status": psycopg.pq.TransactionStatus.IDLE})()

    def execute(self, statement, parameters=None):
        if self.fail_ping and statement == "SELECT 1":
            raise psycopg.OperationalError("server closed the connection")
        self.statements.append(statement)
        return self

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


@pytest.fixture
def fake_pg(monkeypatch):
    made: list[FakePgConnection] = []

    def connect(*args, **kwargs):
        made.append(FakePgConnection())
        return made[-1]

    monkeypatch.setattr("storage.connections.psycopg.connect", connect)
    return made


def test_pg_reuses_an_idle_connection(fake_pg):
    services = DataServices(pg_dsn="postgresql://u:p@127.0.0.1:5432/db")
    with services.pg() as connection:
        connection.execute("SELECT a")
    with services.pg() as connection:
        connection.execute("SELECT b")
    assert len(fake_pg) == 1
    assert fake_pg[0].statements == ["SELECT a", "SELECT 1", "SELECT b"]
    assert fake_pg[0].commits == 2  # every use is still its own committed transaction
    assert not fake_pg[0].closed


def test_pg_closes_a_connection_whose_transaction_failed(fake_pg):
    services = DataServices(pg_dsn="postgresql://u:p@127.0.0.1:5432/db")
    with pytest.raises(RuntimeError):
        with services.pg():
            raise RuntimeError("query failed")
    assert fake_pg[0].rollbacks == 1 and fake_pg[0].closed
    with services.pg():
        pass
    assert len(fake_pg) == 2


def test_pg_replaces_an_idle_connection_the_server_closed(fake_pg):
    services = DataServices(pg_dsn="postgresql://u:p@127.0.0.1:5432/db")
    with services.pg():
        pass
    fake_pg[0].fail_ping = True  # for example, PostgreSQL restarted
    with services.pg() as connection:
        connection.execute("SELECT c")
    assert fake_pg[0].closed
    assert len(fake_pg) == 2 and fake_pg[1].statements == ["SELECT c"]


def test_pg_keeps_at_most_a_few_idle_connections_and_close_ends_them(fake_pg):
    services = DataServices(pg_dsn="postgresql://u:p@127.0.0.1:5432/db")
    opened = [services.pg() for _ in range(PG_IDLE_CONNECTIONS + 2)]
    for manager in opened:
        manager.__enter__()
    for manager in opened:
        manager.__exit__(None, None, None)
    assert sum(not connection.closed for connection in fake_pg) == PG_IDLE_CONNECTIONS
    services.close()
    assert all(connection.closed for connection in fake_pg)


def test_pg_closes_a_connection_left_inside_a_transaction(fake_pg):
    services = DataServices(pg_dsn="postgresql://u:p@127.0.0.1:5432/db")
    with services.pg() as connection:
        connection.info.transaction_status = psycopg.pq.TransactionStatus.INTRANS  # the commit did not end it
    assert fake_pg[0].closed
    with services.pg():
        pass
    assert len(fake_pg) == 2


def test_pg_does_not_reuse_a_long_idle_connection(fake_pg, monkeypatch):
    services = DataServices(pg_dsn="postgresql://u:p@127.0.0.1:5432/db")
    with services.pg():
        pass
    later = time.monotonic() + PG_IDLE_SECONDS + 1
    monkeypatch.setattr("storage.connections.time.monotonic", lambda: later)
    with services.pg():
        pass
    assert fake_pg[0].closed and "SELECT 1" not in fake_pg[0].statements
    assert len(fake_pg) == 2


# -- embeddings ------------------------------------------------------------------


def test_the_endpoint_reuses_one_embeddings_client_for_each_server_and_model():
    endpoint = OpenAICompatibleEndpoint()
    first = endpoint._embedder("http://h/v1", "k", "embed-a")
    assert endpoint._embedder("http://h/v1", "k", "embed-a") is first
    assert endpoint._embedder("http://h/v1", "k", "embed-b") is not first
    assert endpoint._embedder("http://other/v1", "k", "embed-a") is not first


class EmbedEndpoint:
    def __init__(self, delay: float = 0.0, fail: bool = False) -> None:
        self.delay = delay
        self.fail = fail
        self.calls: list[list[str]] = []
        self.lock = threading.Lock()

    def embed(self, base_url, api_key, model, texts):
        with self.lock:
            self.calls.append(list(texts))
        time.sleep(self.delay)
        if self.fail:
            raise EndpointUnavailable("server down")
        return [[float(len(text)), 1.0] for text in texts]


DEFAULT = ModelConnection("default", "http://127.0.0.1:1234/v1", "OPENAI_API_KEY", StructuredOutputMethod.AUTO)
REF = ModelRef("default", "embed-a")


def connections(tmp_path, endpoint) -> ModelConnections:
    store = SqliteConnectionStore(tmp_path / "runtime.sqlite")
    return ModelConnections(store, endpoint, {"OPENAI_API_KEY": "local-key"}, lambda host: ["127.0.0.1"], DEFAULT)


def test_a_repeated_query_is_embedded_once(tmp_path):
    endpoint = EmbedEndpoint()
    service = connections(tmp_path, endpoint)
    first = service.embed(REF, ["orchid relay port"])
    first[0].append(99.0)  # a caller changing its copy does not change the cache
    assert service.embed(REF, ["orchid relay port"]) == [[17.0, 1.0]]
    assert endpoint.calls == [["orchid relay port"]]
    service.embed(ModelRef("default", "embed-b"), ["orchid relay port"])
    assert len(endpoint.calls) == 2  # another model is another vector


def test_two_branches_embedding_the_same_query_at_once_make_one_call(tmp_path):
    endpoint = EmbedEndpoint(delay=0.05)
    service = connections(tmp_path, endpoint)
    results: list[list[list[float]]] = []
    threads = [threading.Thread(target=lambda: results.append(service.embed(REF, ["same query"]))) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert endpoint.calls == [["same query"]]
    assert results == [[[10.0, 1.0]]] * 4


def test_a_failed_query_embedding_is_not_cached(tmp_path):
    endpoint = EmbedEndpoint(fail=True)
    service = connections(tmp_path, endpoint)
    with pytest.raises(StructuredOutputFailed):
        service.embed(REF, ["q"])
    endpoint.fail = False
    assert service.embed(REF, ["q"]) == [[1.0, 1.0]]
    assert len(endpoint.calls) == 2


def test_batches_are_never_cached(tmp_path):
    endpoint = EmbedEndpoint()
    service = connections(tmp_path, endpoint)
    service.embed(REF, ["a", "b"])
    service.embed(REF, ["a", "b"])
    assert endpoint.calls == [["a", "b"], ["a", "b"]]


def test_a_long_single_text_is_not_cached(tmp_path):
    endpoint = EmbedEndpoint()
    service = connections(tmp_path, endpoint)
    chunk = "word " * 1000
    service.embed(REF, [chunk])
    service.embed(REF, [chunk])
    assert len(endpoint.calls) == 2
