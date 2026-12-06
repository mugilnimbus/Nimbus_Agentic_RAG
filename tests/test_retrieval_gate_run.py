"""Tests of run_gate with a fake test bench api (Issue #16)."""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path

import pytest
from recipes.validation import receive_draft

ROOT = Path(__file__).resolve().parents[1]
STAGES = {"a": 1}


def _script():
    spec = importlib.util.spec_from_file_location("run_experiment_run_gate", ROOT / "scripts" / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = Path(tempfile.mkdtemp())  # reports go to a throwaway folder
    return module


class FakeApi:
    def __init__(self, experiment: dict, recipes: list[dict] | None = None, refuse: bool = False) -> None:
        self.experiment = experiment
        self.recipes = recipes or []
        self.refuse = refuse
        self.calls: list[tuple[str, str, dict | None]] = []

    def json(self, method: str, path: str, payload: dict | None = None) -> dict:
        self.calls.append((method, path, payload))
        if path == "/api/testbench/recipes" and method == "GET":
            return {"recipes": self.recipes}
        if path == "/api/testbench/recipes" and method == "POST":
            if self.refuse:
                raise SystemExit("POST /api/testbench/recipes failed: HTTP 400: refused")
            receive_draft(payload)
            return {"recipe": {"id": f"r_{payload['kind']}", **payload}}
        if path == "/api/testbench/experiments":
            return {"experiment": {"id": "exp_1"}}
        if path == "/api/testbench/experiments/exp_1":
            return {"experiment": self.experiment}
        raise AssertionError(f"Unexpected call {method} {path}")


def _gate_file(tmp_path: Path) -> Path:
    path = tmp_path / "gate.json"
    path.write_text(json.dumps({
        "dataset": "bundled", "margin": 0.02,
        "ingestion": {"name": "Gate ingestion", "stages": STAGES},
        "retrieval": {"name": "Gate retrieval", "stages": STAGES},
        "baseline": {"mrr": 0.9, "hit_rate": 1.0},
    }), encoding="utf-8")
    return path


def _done(mrr: float, hit_rate: float) -> dict:
    row = {"ingestion_name": "I", "retrieval_name": "R", "mrr": mrr, "hit_rate": hit_rate, "p95_latency_ms": 100, "mrr_spread": 0.0}
    return {"id": "exp_1", "status": "complete", "report": {"metrics": ["mrr", "hit_rate"], "rows": [row]}}


def test_run_gate_passes_and_starts_a_retrieval_only_experiment(tmp_path, capsys):
    api = FakeApi(_done(0.91, 1.0))
    assert _script().run_gate(api, _gate_file(tmp_path), False) == 0
    started = next(p for m, path, p in api.calls if m == "POST" and path == "/api/testbench/experiments")
    assert started == {"dataset_id": "bundled", "ingestion_recipes": ["r_ingestion"], "retrieval_recipes": ["r_retrieval"], "with_answers": False, "repeats": 1}
    assert "| Ingestion |" in capsys.readouterr().out


def test_run_gate_fails_with_exit_1_when_mrr_drops(tmp_path, capsys):
    assert _script().run_gate(FakeApi(_done(0.5, 1.0)), _gate_file(tmp_path), False) == 1
    assert "mrr" in capsys.readouterr().out.lower()


def test_run_gate_update_rewrites_the_baseline_and_returns_0(tmp_path):
    path = _gate_file(tmp_path)
    assert _script().run_gate(FakeApi(_done(0.5, 0.75)), path, True) == 0
    assert json.loads(path.read_text(encoding="utf-8"))["baseline"] == {"mrr": 0.5, "hit_rate": 0.75}


def test_run_gate_returns_2_and_prints_the_error_when_the_experiment_failed(tmp_path, capsys):
    api = FakeApi({"status": "failed", "error": "model server down"})
    assert _script().run_gate(api, _gate_file(tmp_path), False) == 2
    assert "model server down" in capsys.readouterr().out


def test_run_gate_failed_experiment_without_an_error_text_does_not_crash(tmp_path, capsys):
    assert _script().run_gate(FakeApi({"status": "failed"}), _gate_file(tmp_path), False) == 2
    assert "no error given" in capsys.readouterr().out


def test_run_gate_returns_2_when_a_recipe_is_refused(tmp_path, capsys):
    assert _script().run_gate(FakeApi(_done(0.9, 1.0), refuse=True), _gate_file(tmp_path), False) == 2
    assert "could not run" in capsys.readouterr().out


def test_run_gate_returns_2_when_the_report_has_no_rows(tmp_path):
    api = FakeApi({"id": "exp_1", "status": "complete", "report": {"metrics": [], "rows": []}})
    assert _script().run_gate(api, _gate_file(tmp_path), False) == 2


def test_run_gate_update_returns_2_when_the_row_lacks_a_metric(tmp_path):
    path = _gate_file(tmp_path)
    before = path.read_text(encoding="utf-8")
    row = {"ingestion_name": "I", "retrieval_name": "R", "mrr": 0.5, "p95_latency_ms": 1, "mrr_spread": 0.0}
    api = FakeApi({"id": "exp_1", "status": "complete", "report": {"metrics": ["mrr"], "rows": [row]}})
    assert _script().run_gate(api, path, True) == 2
    assert path.read_text(encoding="utf-8") == before


def test_run_gate_returns_2_on_timeout(tmp_path, monkeypatch):
    script = _script()
    api = FakeApi({"status": "running"})
    ticks = iter([0.0, 100.0, 200.0])
    monkeypatch.setattr(script.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(script.time, "sleep", lambda _: None)
    assert script.run_gate(api, _gate_file(tmp_path), False, timeout=10) == 2


def test_run_gate_does_not_reuse_a_recipe_of_the_other_kind(tmp_path):
    other = [{"id": "x1", "kind": "retrieval", "name": "Gate ingestion", "stages": STAGES}]
    api = FakeApi(_done(0.9, 1.0), recipes=other)
    assert _script().run_gate(api, _gate_file(tmp_path), False) == 0
    started = next(p for m, path, p in api.calls if m == "POST" and path == "/api/testbench/experiments")
    assert started["ingestion_recipes"] == ["r_ingestion"]


def test_load_gate_refuses_a_baseline_without_numbers(tmp_path):
    path = _gate_file(tmp_path)
    gate = json.loads(path.read_text(encoding="utf-8"))
    gate["baseline"] = {"mrr": "high", "hit_rate": 1.0}
    path.write_text(json.dumps(gate), encoding="utf-8")
    with pytest.raises(ValueError, match="baseline.mrr"):
        _script().load_gate(path)


def test_write_baseline_sorts_nested_keys(tmp_path):
    path = tmp_path / "g.json"
    gate = json.loads(_gate_file(tmp_path).read_text(encoding="utf-8"))
    _script().write_baseline(path, gate, {"mrr": 0.5, "hit_rate": 0.5})
    assert path.read_text(encoding="utf-8") == json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def test_main_runs_a_normal_experiment_end_to_end(tmp_path, monkeypatch, capsys):
    script = _script()
    recipes = [{"id": "i1", "kind": "ingestion", "name": "I1"}, {"id": "r1", "kind": "retrieval", "name": "R1"}]
    api = FakeApi(_done(0.9, 1.0), recipes=recipes)
    monkeypatch.setattr(script, "BenchApi", lambda base_url: api)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    assert script.main(["--base-url", "http://x", "--ingestion", "I1", "--retrieval", "R1"]) == 0
    started = next(p for m, path, p in api.calls if m == "POST" and path == "/api/testbench/experiments")
    assert started["ingestion_recipes"] == ["i1"] and "repeats" not in started and started["dataset_id"] == "bundled"
    assert (tmp_path / "var" / "reports" / "exp_1.md").exists()
    assert "Written to" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [["--ingestion", "I"], ["--retrieval", "R"], ["--dataset", "d"], ["--repeats", "2"], ["--with-answers"]])
def test_parser_rejects_normal_run_options_together_with_gate(extra):
    with pytest.raises(SystemExit) as exc:
        _script().build_parser().parse_args(["--gate", *extra])
    assert exc.value.code == 2
