"""Contract tests of Issue 15 in the RAG app: thumbs up or down on a chat answer, stored and served to the test bench.

The store is a real local SQLite RuntimeStore. The HTTP tests run the real handler on a local port.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from api.server import handler_for
from storage import RuntimeStore

BENCH = "http://127.0.0.1:8102"
EVIL = "https://evil.example"
CITED = {"unit_id": "unit_1", "asset_id": "asset_1", "asset_name": "ops.md", "chunking_strategy": "paragraph",
         "unit_type": "chunk", "title": "Relay", "text": "SECRET CHUNK TEXT", "score": 0.91}


def store_for(tmp_path) -> RuntimeStore:
    return RuntimeStore(tmp_path / "runtime.sqlite")


def turn(store: RuntimeStore, session_id: str, question: str, answer: str, sources=(CITED,)) -> tuple[dict, dict]:
    """One chat turn as the app stores it: a user message, then an assistant message with its cited sources."""
    user = store.add_message(session_id, "user", question)
    assistant = store.add_message(session_id, "assistant", answer, {"sources": list(sources), "mode": "balanced"})
    return user, assistant


# -- RuntimeStore.save_feedback and RuntimeStore.feedback ------------------------------------------


def test_feedback_keeps_the_question_answer_and_cited_sources_of_the_marked_answer(tmp_path):
    store = store_for(tmp_path)
    session = store.create_session("Ops")
    turn(store, session["id"], "Which port?", "Port 7443.")
    _, assistant = turn(store, session["id"], "Which relay code?", "The relay is QX-4419.")
    saved = store.save_feedback(assistant["id"], "up", note="right")
    items = store.feedback()
    assert len(items) == 1 and items[0] == saved
    item = items[0]
    assert item["message_id"] == assistant["id"] and item["session_id"] == session["id"]
    assert item["rating"] == "up" and item["note"] == "right"
    assert item["question"] == "Which relay code?"  # the user message just before it, not the first one
    assert item["answer"] == "The relay is QX-4419."
    assert item["sources"] == [{"asset_id": "asset_1", "asset_name": "ops.md", "unit_id": "unit_1", "title": "Relay"}]
    assert isinstance(item["created_at"], (int, float))


def test_feedback_sources_do_not_carry_the_chunk_text(tmp_path):
    store = store_for(tmp_path)
    session = store.create_session()
    _, assistant = turn(store, session["id"], "Q?", "A.")
    store.save_feedback(assistant["id"], "down")
    assert "SECRET CHUNK TEXT" not in json.dumps(store.feedback())


def test_rejects_a_rating_other_than_up_or_down(tmp_path):
    store = store_for(tmp_path)
    session = store.create_session()
    _, assistant = turn(store, session["id"], "Q?", "A.")
    for rating in ("meh", "", "UP", None, 1):
        with pytest.raises(ValueError):
            store.save_feedback(assistant["id"], rating)
    assert store.feedback() == []


def test_rejects_feedback_for_a_message_that_does_not_exist(tmp_path):
    store = store_for(tmp_path)
    with pytest.raises((LookupError, ValueError), match="(?i)not found"):
        store.save_feedback(999999, "up")
    assert store.feedback() == []


def test_rejects_feedback_on_a_user_message(tmp_path):
    # only an assistant answer can be marked
    store = store_for(tmp_path)
    session = store.create_session()
    user, _ = turn(store, session["id"], "Q?", "A.")
    with pytest.raises((LookupError, ValueError), match="(?i)not found"):
        store.save_feedback(user["id"], "down")
    assert store.feedback() == []


def test_second_feedback_on_the_same_answer_replaces_the_first(tmp_path):
    store = store_for(tmp_path)
    session = store.create_session()
    _, assistant = turn(store, session["id"], "Q?", "A.")
    store.save_feedback(assistant["id"], "up", note="first")
    store.save_feedback(assistant["id"], "down", note="changed my mind")
    items = store.feedback()
    assert len(items) == 1
    assert items[0]["rating"] == "down" and items[0]["note"] == "changed my mind"


def test_feedback_lists_newest_first_and_filters_by_rating_and_limit(tmp_path):
    store = store_for(tmp_path)
    session = store.create_session()
    ids = []
    for index, rating in enumerate(("up", "down", "down", "up")):
        _, assistant = turn(store, session["id"], f"Q{index}?", f"A{index}.")
        store.save_feedback(assistant["id"], rating)
        ids.append(assistant["id"])
    assert [item["message_id"] for item in store.feedback()] == list(reversed(ids))
    assert [item["message_id"] for item in store.feedback(rating="down")] == [ids[2], ids[1]]
    assert [item["message_id"] for item in store.feedback(limit=1)] == [ids[3]]


def test_deleting_a_session_deletes_its_feedback(tmp_path):
    store = store_for(tmp_path)
    gone, kept = store.create_session("gone"), store.create_session("kept")
    _, first = turn(store, gone["id"], "Q1?", "A1.")
    _, second = turn(store, kept["id"], "Q2?", "A2.")
    store.save_feedback(first["id"], "down")
    store.save_feedback(second["id"], "up")
    store.delete_session(gone["id"])
    assert [item["message_id"] for item in store.feedback()] == [second["id"]]


# -- HTTP routes ----------------------------------------------------------------------------------


@pytest.fixture
def served(tmp_path, monkeypatch):
    """The real handler over a real RuntimeStore. The app object passes feedback calls to the store."""
    monkeypatch.setenv("BENCH_PORT", "8102")
    monkeypatch.delenv("BENCH_HOST", raising=False)
    store = store_for(tmp_path)
    app = SimpleNamespace(
        runtime=store,
        save_feedback=lambda *args, **kwargs: store.save_feedback(*args, **kwargs),
        feedback=lambda *args, **kwargs: store.feedback(*args, **kwargs),
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield store, server.server_port
    finally:
        server.shutdown()


def call(port: int, method: str, path: str, body: dict | None = None, origin: str | None = None):
    headers = {"Content-Type": "application/json"}
    if origin:
        headers["Origin"] = origin
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            raw = response.read()
            return response.status, response.headers.get("Access-Control-Allow-Origin"), json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            payload = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            payload = None
        return exc.code, exc.headers.get("Access-Control-Allow-Origin"), payload


def test_feedback_route_saves_a_rating_and_returns_the_item(served):
    store, port = served
    session = store.create_session()
    _, assistant = turn(store, session["id"], "Which port?", "Port 7443.")
    status, _, body = call(port, "POST", f"/api/messages/{assistant['id']}/feedback", {"rating": "down", "note": "wrong port"})
    assert status == 200
    assert body["message_id"] == assistant["id"] and body["rating"] == "down" and body["note"] == "wrong port"
    assert body["question"] == "Which port?" and body["answer"] == "Port 7443."
    assert [item["message_id"] for item in store.feedback()] == [assistant["id"]]


def test_feedback_route_refuses_a_bad_rating_with_400(served):
    store, port = served
    session = store.create_session()
    _, assistant = turn(store, session["id"], "Q?", "A.")
    status, _, body = call(port, "POST", f"/api/messages/{assistant['id']}/feedback", {"rating": "meh"})
    assert status == 400 and body and body.get("error")
    assert store.feedback() == []


def test_feedback_route_refuses_an_unknown_message(served):
    store, port = served
    status, _, body = call(port, "POST", "/api/messages/424242/feedback", {"rating": "up"})
    error = (body or {}).get("error", "")
    assert status in {400, 404} and error != "Not found."  # the generic reply for a route that does not exist
    assert "message" in error.lower() and "not found" in error.lower()


def test_feedback_listing_answers_the_test_bench_origin_with_cors(served):
    store, port = served
    session = store.create_session()
    _, up = turn(store, session["id"], "Q1?", "A1.")
    _, down = turn(store, session["id"], "Q2?", "A2.")
    store.save_feedback(up["id"], "up")
    store.save_feedback(down["id"], "down")
    status, allow, body = call(port, "GET", "/api/feedback?rating=down&limit=50", origin=BENCH)
    assert status == 200 and allow == BENCH
    assert [item["message_id"] for item in body["feedback"]] == [down["id"]]


def test_feedback_listing_refuses_another_origin_with_403(served):
    # the feedback holds chat text; no other site may read it
    store, port = served
    session = store.create_session()
    _, assistant = turn(store, session["id"], "Q?", "private answer")
    store.save_feedback(assistant["id"], "up")
    status, allow, body = call(port, "GET", "/api/feedback", origin=EVIL)
    assert status == 403 and allow is None
    assert "private answer" not in json.dumps(body)


def test_feedback_listing_preflight_allows_only_the_test_bench_origin(served):
    _, port = served
    status, allow, _ = call(port, "OPTIONS", "/api/feedback", origin=BENCH)
    assert status in {200, 204} and allow == BENCH
    status, allow, _ = call(port, "OPTIONS", "/api/feedback", origin=EVIL)
    assert status == 403 and allow is None


def test_feedback_listing_keeps_the_pipeline_preflight_working(served):
    # the new cross-origin route must not break the existing one
    _, port = served
    status, allow, _ = call(port, "OPTIONS", "/api/pipeline", origin=BENCH)
    assert status == 204 and allow == BENCH
    status, allow, _ = call(port, "GET", "/api/feedback", origin=BENCH)
    assert status == 200 and allow == BENCH
