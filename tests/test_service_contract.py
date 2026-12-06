"""Shared service facts: error codes on both services, the request size limit, the version, and log retention."""

from __future__ import annotations

import json
import sqlite3
import time

import pytest

from config import app_version, error_code, max_request_bytes, with_error_code
from storage import RuntimeStore
from tests.test_feedback_security import app_port, bench_port, call  # noqa: F401  (pytest fixtures)


def test_error_codes_are_stable_names():
    assert [error_code(s) for s in (400, 403, 404, 409, 413, 503, 500)] == [
        "bad_request", "forbidden", "not_found", "conflict", "too_large", "unavailable", "internal"]


def test_only_error_bodies_get_a_code():
    assert with_error_code({"ok": True}, 200) == {"ok": True}
    assert with_error_code({"error": "x"}, 404) == {"error": "x", "code": "not_found"}
    assert with_error_code({"error": "x", "code": "own"}, 409)["code"] == "own"


def test_both_services_send_the_code(app_port, bench_port):  # noqa: F811
    for port, host in ((app_port, "evil.example:8099"), (bench_port, "evil.example:8102")):
        status, _, raw = call(port, "GET", "/api/health", host=host)
        assert status == 403 and json.loads(raw)["code"] == "forbidden"


def test_request_limit_is_200_mib_by_default(monkeypatch):
    monkeypatch.delenv("MAX_REQUEST_BYTES", raising=False)
    assert max_request_bytes() == 200 * 1024 * 1024
    monkeypatch.setenv("MAX_REQUEST_BYTES", "10")
    assert max_request_bytes() == 10


def test_bench_refuses_a_body_over_the_limit(bench_port, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MAX_REQUEST_BYTES", "10")
    status, _, raw = call(bench_port, "POST", "/api/testbench/reset/clear-runs", body={"confirm": True, "pad": "x" * 50})
    assert status == 413 and json.loads(raw)["code"] == "too_large"


def test_version_is_the_package_version():
    assert app_version() not in {"", "unknown"}


def _age(path, days):
    old = time.time() - days * 86400
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE logs SET timestamp=?", (old,))
        connection.execute("UPDATE timings SET timestamp=?", (old,))
        connection.execute("UPDATE execution_runs SET started_at=?", (old,))


def _counts(path):
    with sqlite3.connect(path) as connection:
        return [connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("logs", "timings", "execution_runs", "execution_steps")]


def _seed(store):
    store.log("info", "test", "event", "old line")
    store.record_timing("test", "op", 1.0)
    run = store.start_execution("retrieval", "old run")
    store.record_execution_step(run, "test", "step", 1.0)
    store.complete_execution(run)


@pytest.mark.parametrize("days,kept", [("30", False), ("0", True)])
def test_old_telemetry_is_pruned_at_start(tmp_path, monkeypatch, days, kept):
    path = tmp_path / "runtime.sqlite"
    _seed(RuntimeStore(path))
    assert all(_counts(path))
    _age(path, 31)
    monkeypatch.setenv("LOG_RETENTION_DAYS", days)
    RuntimeStore(path)
    assert all(_counts(path)) if kept else _counts(path) == [0, 0, 0, 0]


def test_recent_telemetry_stays(tmp_path, monkeypatch):
    path = tmp_path / "runtime.sqlite"
    _seed(RuntimeStore(path))
    _age(path, 5)
    monkeypatch.delenv("LOG_RETENTION_DAYS", raising=False)
    RuntimeStore(path)
    assert all(_counts(path))


def test_model_ingestion_of_a_path_needs_the_users_words():
    from application.chat import refuse_unnamed_path
    refuse_unnamed_path({"source_type": "text", "source": "notes"}, "")
    refuse_unnamed_path({"source_type": "path", "source": "/data/a.pdf"}, "please ingest /data/a.pdf now")
    for message in ("", "summarise my notes", "ingest /data/a.pdf"):
        with pytest.raises(ValueError, match="Refused"):
            refuse_unnamed_path({"source_type": "path", "source": "/home/me/.ssh/id_rsa"}, message)


def test_correction_rate_counts_the_latest_ratings(tmp_path):
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    assert store.correction_rate() == {"rated": 0, "down": 0, "rate": None, "window": 50,
                                           "threshold": 0.2, "review_needed": False}
    session = store.create_session()["id"]
    answers = [store.add_message(session, "assistant", f"answer {n}")["id"] for n in range(5)]
    for message_id, rating in zip(answers, ["up", "up", "up", "up", "down"]):
        store.save_feedback(message_id, rating)
    assert store.correction_rate() == {"rated": 5, "down": 1, "rate": 0.2, "window": 50,
                                       "threshold": 0.2, "review_needed": False}
    store.save_feedback(answers[0], "down")
    summary = store.performance_summary()["correction"]
    assert summary["rate"] == 0.4 and summary["review_needed"] is True


@pytest.mark.parametrize("usage", [{"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
                                   {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}])
def test_performance_counts_both_usage_spellings(tmp_path, usage):
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    store.record_timing("llm", "chat_completion", 5.0, metadata={"usage": usage})
    assert store.performance_summary()["llm_usage"] == {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
