from pathlib import Path

from scripts import nimbusctl


def write(path: Path, content: str = "generated") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_clean_generated_files_removes_only_application_generated_state(tmp_path):
    generated = [
        tmp_path / "__pycache__" / "main.pyc",
        tmp_path / ".pytest_cache" / "state",
        tmp_path / ".ruff_cache" / "state",
        tmp_path / "src" / "feature" / "__pycache__" / "module.pyc",
        tmp_path / "src" / "nimbus_agentic_rag.egg-info" / "PKG-INFO",
        tmp_path / "tests" / "__pycache__" / "test_app.pyc",
        tmp_path / "graphify-out" / "graph.json",
        tmp_path / "data" / "runtime" / "nimbus.out.log",
        tmp_path / "data" / "runtime.sqlite",
        tmp_path / "data" / "evaluation-runtime.sqlite-wal",
        tmp_path / "data" / "prompt-overrides" / "assistant" / "system.md",
        tmp_path / "eval_data" / "reports" / "run.json",
        tmp_path / "nimbus.log",
    ]
    preserved = [
        tmp_path / ".env",
        tmp_path / ".venv" / "Lib" / "site-packages" / "keep.py",
        tmp_path / "docs" / "project" / "USER_INTENT.md",
        tmp_path / "src" / "application" / "service.py",
        tmp_path / "tests" / "test_real.py",
        tmp_path / "eval_data" / "manifest.json",
        tmp_path / "eval_data" / "questions.json",
        tmp_path / "eval_data" / "sources" / "source.txt",
        tmp_path / "eval_data" / "reports" / ".gitkeep",
        tmp_path / "data" / "docker-data-marker",
        tmp_path / "docker-compose.data.yml",
    ]
    for path in [*generated, *preserved]:
        write(path)

    result = nimbusctl.clean_generated_files(tmp_path)

    assert result["files"] >= len(generated)
    assert result["bytes"] > 0
    assert all(not path.exists() for path in generated)
    assert all(path.exists() for path in preserved)


def test_clean_application_does_not_touch_docker_unless_restart_is_requested(monkeypatch):
    events = []
    monkeypatch.setattr(nimbusctl, "stop_nimbus", lambda: events.append("stop_app"))
    monkeypatch.setattr(nimbusctl, "stop_bench", lambda: events.append("stop_bench"))
    monkeypatch.setattr(nimbusctl, "port_open", lambda *_args: False)
    monkeypatch.setattr(
        nimbusctl,
        "clean_generated_files",
        lambda: {"paths": 2, "files": 3, "bytes": 10},
    )
    monkeypatch.setattr(
        nimbusctl,
        "start_data_platform",
        lambda: events.append("start_data"),
    )
    monkeypatch.setattr(nimbusctl, "start_nimbus", lambda foreground=False: events.append("start_app") or True)
    monkeypatch.setattr(nimbusctl, "start_bench", lambda foreground=False: events.append("start_bench") or True)

    nimbusctl.clean_application()
    assert events == ["stop_app", "stop_bench"]

    events.clear()
    nimbusctl.clean_application(start_after=True)
    assert events == ["stop_app", "stop_bench", "start_data", "start_app", "start_bench"]


def test_clean_application_refuses_to_delete_while_port_is_still_in_use(monkeypatch):
    cleaned = []
    monkeypatch.setattr(nimbusctl, "stop_nimbus", lambda: None)
    monkeypatch.setattr(nimbusctl, "stop_bench", lambda: None)
    monkeypatch.setattr(nimbusctl, "port_open", lambda *_args: True)
    monkeypatch.setattr(nimbusctl, "clean_generated_files", lambda: cleaned.append(True))

    try:
        nimbusctl.clean_application()
    except SystemExit as exc:
        assert "still in use" in str(exc)
    else:
        raise AssertionError("clean_application should stop before deleting live runtime files")
    assert cleaned == []


def test_stop_one_service_never_stops_the_other(monkeypatch):
    events = []
    monkeypatch.setattr(nimbusctl, "stop_nimbus", lambda: events.append("app"))
    monkeypatch.setattr(nimbusctl, "stop_bench", lambda: events.append("bench"))

    nimbusctl.stop_services("bench")
    assert events == ["bench"]
    events.clear()
    nimbusctl.stop_services("app")
    assert events == ["app"]


def test_failed_start_of_one_service_does_not_stop_the_other(monkeypatch):
    events = []

    def fail_app(foreground=False):
        raise SystemExit("port in use")

    monkeypatch.setattr(nimbusctl, "start_nimbus", fail_app)
    monkeypatch.setattr(nimbusctl, "start_bench", lambda foreground=False: events.append("bench") or True)
    monkeypatch.setattr(nimbusctl, "stop_services", lambda *_a: events.append("stop"))

    try:
        nimbusctl.start_services("all")
    except SystemExit as exc:
        assert "app" in str(exc)
    else:
        raise AssertionError("a failed start must be reported")
    assert events == ["bench"]


def test_foreground_refuses_all():
    try:
        nimbusctl.start_services("all", foreground=True)
    except SystemExit as exc:
        assert "one service" in str(exc)
    else:
        raise AssertionError("foreground with all must be refused")
