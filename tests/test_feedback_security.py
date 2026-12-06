"""Cross-origin and DNS-rebinding rules of the two services, over real local sockets."""

from __future__ import annotations

import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from api.server import handler_for as app_handler
from bench_api.server import handler_for as bench_handler
from storage import RuntimeStore
from testbench.datasets import DatasetRefused
from tests.test_feedback_bench import file, item
from tests.test_testbench import datasets_for

BENCH = "http://127.0.0.1:8102"
EVIL = "https://evil.example"


def serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def app_port(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_PORT", "8102")
    monkeypatch.delenv("BENCH_HOST", raising=False)
    monkeypatch.delenv("NIMBUS_ALLOW_REMOTE", raising=False)
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    app = SimpleNamespace(
        runtime=store,
        feedback=lambda *a, **k: store.feedback(*a, **k),
        asset_original=lambda asset_id: (b"original bytes", "text/plain", "ops.txt"),
        adopt_pipeline=lambda body: {"active": True},
    )
    server = serve(app_handler(app))
    yield server.server_port
    server.shutdown()


@pytest.fixture
def bench_port(monkeypatch):
    monkeypatch.delenv("NIMBUS_ALLOW_REMOTE", raising=False)
    server = serve(bench_handler(SimpleNamespace(health=lambda: {"ok": True}, runtime=SimpleNamespace(log=lambda *a, **k: None))))
    yield server.server_port
    server.shutdown()


def call(port, method, path, host=None, origin=None, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Host": host or f"127.0.0.1:{port}", "Content-Type": "application/json"}
    if origin is not None:
        headers["Origin"] = origin
    connection.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
    response = connection.getresponse()
    raw = response.read()
    result = (response.status, {key.lower(): value for key, value in response.getheaders()}, raw)
    connection.close()
    return result


@pytest.mark.parametrize("method,path", [("GET", "/api/feedback"), ("GET", "/api/assets/asset_1/original"),
                                         ("POST", "/api/pipeline"), ("OPTIONS", "/api/feedback"), ("GET", "/api/health")])
def test_app_refuses_a_foreign_host_header(app_port, method, path):
    status, headers, _ = call(app_port, method, path, host="evil.example:8099", body={} if method == "POST" else None)
    assert status == 403 and "access-control-allow-origin" not in headers


def test_app_refuses_the_right_name_with_another_port(app_port):
    assert call(app_port, "GET", "/api/feedback", host="127.0.0.1:1")[0] == 403


def test_bench_refuses_a_foreign_host_header(bench_port):
    assert call(bench_port, "GET", "/api/health", host="evil.example:8102")[0] == 403
    assert call(bench_port, "POST", "/api/testbench/reset/clear-runs", host="evil.example:8102", body={"confirm": True})[0] == 403


def test_same_origin_requests_still_work(app_port, bench_port):
    assert call(app_port, "GET", "/api/feedback")[0] == 200
    assert call(app_port, "GET", "/api/feedback", host=f"localhost:{app_port}")[0] == 200
    assert call(app_port, "GET", "/api/feedback", origin=f"http://127.0.0.1:{app_port}")[0] == 200
    assert call(bench_port, "GET", "/api/health")[0] == 200


def test_original_answers_the_bench_origin_and_refuses_others(app_port):
    status, headers, body = call(app_port, "GET", "/api/assets/asset_1/original", origin=BENCH)
    assert status == 200 and headers["access-control-allow-origin"] == BENCH and body == b"original bytes"
    status, headers, _ = call(app_port, "GET", "/api/assets/asset_1/original", origin=EVIL)
    assert status == 403 and "access-control-allow-origin" not in headers
    assert call(app_port, "GET", "/api/assets/asset_1/original", origin="null")[0] == 403
    assert call(app_port, "GET", "/api/feedback", origin="null")[0] == 403


def test_preflight_advertises_only_the_methods_of_each_path(app_port):
    for path, methods in (("/api/pipeline", "POST, OPTIONS"), ("/api/feedback", "GET, OPTIONS"),
                          ("/api/assets/asset_1/original", "GET, OPTIONS")):
        status, headers, _ = call(app_port, "OPTIONS", path, origin=BENCH)
        assert status == 204 and headers["access-control-allow-origin"] == BENCH
        assert headers["access-control-allow-methods"] == methods
        assert call(app_port, "OPTIONS", path, origin=EVIL)[0] == 403


def test_credentials_are_never_allowed(app_port):
    for method, path in (("GET", "/api/feedback"), ("OPTIONS", "/api/feedback"), ("GET", "/api/assets/asset_1/original")):
        _, headers, _ = call(app_port, method, path, origin=BENCH)
        assert "access-control-allow-credentials" not in headers


def test_import_gives_each_same_named_asset_its_own_source(tmp_path):
    datasets, _ = datasets_for(tmp_path)
    one = {**file(text="Relay QX-4419 uses port 9000."), "asset_id": "asset_a"}
    two = {**file(text="Relay ZZ-1 uses port 7000."), "asset_id": "asset_b"}
    cited = lambda asset_id, message_id: {**item(message_id, "up"), "sources": [
        {"asset_id": asset_id, "asset_name": "ops.md", "unit_id": "u", "title": "T"}]}
    result = datasets.import_feedback("new", [cited("asset_a", 1), cited("asset_b", 2)], [one, two])
    assert result["files"] == 2
    names = sorted(source["name"] for source in datasets.get(result["dataset_id"])["sources"])
    assert names == ["ops (2).md", "ops.md"]
    drafts = {d["case"]["origin"]["message_id"]: d["case"] for d in datasets.drafts(result["dataset_id"])["drafts"]}
    assert drafts[1]["expected_sources"] == ["ops.md"] and drafts[2]["expected_sources"] == ["ops (2).md"]
    again = datasets.import_feedback(result["dataset_id"], [cited("asset_a", 3)], [one])
    assert again["files"] == 0  # the same asset is not added twice


def test_import_dedupes_on_session_and_message_and_checks_the_items(tmp_path):
    datasets, _ = datasets_for(tmp_path)
    dataset_id = datasets.import_feedback("new", [item(1, "up")], [file()])["dataset_id"]
    other = {**item(1, "up"), "session_id": "session_other"}
    result = datasets.import_feedback(dataset_id, [item(1, "up"), other], [])
    assert result["drafts"] == 1 and result["skipped"] == 1
    with pytest.raises(DatasetRefused):
        datasets.import_feedback(dataset_id, [{**item(5, "up"), "message_id": True}], [])
    with pytest.raises(DatasetRefused, match="1000"):
        datasets.import_feedback(dataset_id, [item(n, "up") for n in range(1001)], [])


def test_messages_carry_the_saved_rating(tmp_path):
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    session = store.create_session()
    store.add_message(session["id"], "user", "Q?")
    answer = store.add_message(session["id"], "assistant", "A.")
    store.save_feedback(answer["id"], "down")
    assert [m.get("rating") for m in store.messages(session["id"])] == [None, "down"]
