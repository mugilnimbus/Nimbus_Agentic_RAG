"""Contract tests of the retrieval regression gate in the experiment script (Issue #16).

The gate reads bench/retrieval-gate.json, makes sure its two recipes exist with the saved
stages, runs one retrieval experiment, and fails when MRR or hit rate drops more than the
margin below the stored baseline.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from recipes.validation import receive_draft

ROOT = Path(__file__).resolve().parents[1]
GATE_FILE = ROOT / "bench" / "retrieval-gate.json"
RECIPES = "/api/testbench/recipes"

INGESTION_STAGES = {"chunker": {"type": "structure"}, "embedder": {"model": "embeddinggemma"}}
RETRIEVAL_STAGES = {"search": {"type": "hybrid", "fusion": "rrf"}, "top_k": 5}


def _script():
    spec = importlib.util.spec_from_file_location("run_experiment_under_test", ROOT / "scripts" / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gate(**overrides) -> dict:
    gate = {
        "dataset": "bundled",
        "margin": 0.02,
        "ingestion": {"name": "Gate ingestion", "stages": INGESTION_STAGES},
        "retrieval": {"name": "Gate retrieval", "stages": RETRIEVAL_STAGES},
        "baseline": {"mrr": 0.8, "hit_rate": 0.9},
    }
    gate.update(overrides)
    return gate


class FakeApi:
    """Stands in for BenchApi: keeps recipes in memory and records every call."""

    def __init__(self, recipes: list[dict] | None = None) -> None:
        self.recipes = [dict(recipe) for recipe in recipes or []]
        self.calls: list[tuple[str, str, dict | None]] = []
        self._next = 100

    def json(self, method: str, path: str, payload: dict | None = None) -> dict:
        self.calls.append((method, path, payload))
        base, _, query = path.partition("?")
        if method == "GET" and base == RECIPES:
            kind = query.split("kind=", 1)[1].split("&", 1)[0] if "kind=" in query else None
            return {"recipes": [dict(r) for r in self.recipes if kind is None or r["kind"] == kind]}
        if method in {"POST", "PUT"}:
            receive_draft(payload)  # refuse a body the server would refuse
        if method == "POST" and base == RECIPES:
            self._next += 1
            recipe = {"id": f"recipe_{self._next}", **payload}
            self.recipes.append(recipe)
            return {"recipe": dict(recipe)}
        if method == "PUT" and base.startswith(RECIPES + "/"):
            recipe_id = base.rsplit("/", 1)[-1]
            recipe = next(r for r in self.recipes if r["id"] == recipe_id)
            recipe.update({key: value for key, value in payload.items() if key != "id"})
            return {"recipe": dict(recipe)}
        raise AssertionError(f"Unexpected call {method} {path}")

    def writes(self) -> list[tuple[str, str, dict | None]]:
        return [call for call in self.calls if call[0] in {"POST", "PUT", "DELETE"}]


# gate_verdict


def test_gate_passes_when_both_metrics_match_the_baseline():
    ok, lines = _script().gate_verdict({"mrr": 0.8, "hit_rate": 0.9}, {"mrr": 0.8, "hit_rate": 0.9}, 0.02)
    assert ok is True
    assert isinstance(lines, list)


def test_gate_fails_when_mrr_drops_more_than_the_margin():
    ok, lines = _script().gate_verdict({"mrr": 0.77, "hit_rate": 0.9}, {"mrr": 0.8, "hit_rate": 0.9}, 0.02)
    assert ok is False
    assert any("mrr" in line.lower() for line in lines)


def test_gate_fails_when_hit_rate_drops_more_than_the_margin():
    ok, lines = _script().gate_verdict({"mrr": 0.8, "hit_rate": 0.87}, {"mrr": 0.8, "hit_rate": 0.9}, 0.02)
    assert ok is False
    assert any("hit_rate" in line.lower() or "hit rate" in line.lower() for line in lines)


def test_gate_passes_at_exactly_the_margin_boundary():
    # Binary-exact values so the boundary is not blurred by floating-point error: 0.75 - 0.25 == 0.5
    ok, _ = _script().gate_verdict({"mrr": 0.5, "hit_rate": 0.5}, {"mrr": 0.75, "hit_rate": 0.75}, 0.25)
    assert ok is True


def test_gate_fails_just_below_the_margin_boundary():
    ok, _ = _script().gate_verdict({"mrr": 0.4999, "hit_rate": 0.5}, {"mrr": 0.75, "hit_rate": 0.75}, 0.25)
    assert ok is False


def test_gate_passes_when_metrics_improve_on_the_baseline():
    ok, _ = _script().gate_verdict({"mrr": 0.95, "hit_rate": 1.0}, {"mrr": 0.8, "hit_rate": 0.9}, 0.02)
    assert ok is True


def test_gate_failure_line_names_the_metric_value_baseline_and_allowed_minimum():
    ok, lines = _script().gate_verdict({"mrr": 0.7, "hit_rate": 0.9}, {"mrr": 0.8, "hit_rate": 0.9}, 0.02)
    assert ok is False
    mrr_lines = [line for line in lines if "mrr" in line.lower()]
    assert mrr_lines, lines
    line = mrr_lines[0]
    assert "0.7" in line  # the measured value
    assert "0.8" in line  # the baseline
    assert "0.78" in line  # the allowed minimum: baseline - margin


def test_gate_reports_every_failing_metric_not_only_the_first():
    ok, lines = _script().gate_verdict({"mrr": 0.5, "hit_rate": 0.5}, {"mrr": 0.8, "hit_rate": 0.9}, 0.02)
    text = "\n".join(lines).lower()
    assert ok is False
    assert "mrr" in text
    assert "hit_rate" in text or "hit rate" in text


@pytest.mark.parametrize("missing", ["mrr", "hit_rate"])
def test_gate_fails_with_a_clear_line_instead_of_a_key_error_when_a_metric_is_missing(missing):
    row = {"mrr": 0.9, "hit_rate": 0.95}
    del row[missing]
    ok, lines = _script().gate_verdict(row, {"mrr": 0.8, "hit_rate": 0.9}, 0.02)
    assert ok is False
    text = "\n".join(lines).lower()
    assert missing in text or missing.replace("_", " ") in text


# ensure_gate_recipes


def test_ensure_gate_recipes_creates_both_recipes_when_none_exist():
    api = FakeApi()
    ingestion_id, retrieval_id = _script().ensure_gate_recipes(api, _gate())
    posts = [call for call in api.writes() if call[0] == "POST"]
    assert len(posts) == 2
    assert all(call[1] == RECIPES for call in posts)
    created = {payload["kind"]: payload for _, _, payload in posts}
    assert created["ingestion"]["name"] == "Gate ingestion"
    assert created["ingestion"]["stages"] == INGESTION_STAGES
    assert created["retrieval"]["name"] == "Gate retrieval"
    assert created["retrieval"]["stages"] == RETRIEVAL_STAGES
    by_kind = {recipe["kind"]: recipe["id"] for recipe in api.recipes}
    assert (ingestion_id, retrieval_id) == (by_kind["ingestion"], by_kind["retrieval"])


def test_ensure_gate_recipes_makes_no_writes_when_saved_recipes_match():
    api = FakeApi([
        {"id": "recipe_1", "kind": "ingestion", "name": "Gate ingestion", "stages": INGESTION_STAGES},
        {"id": "recipe_2", "kind": "retrieval", "name": "Gate retrieval", "stages": RETRIEVAL_STAGES},
        {"id": "recipe_3", "kind": "retrieval", "name": "Something else", "stages": {}},
    ])
    assert _script().ensure_gate_recipes(api, _gate()) == ("recipe_1", "recipe_2")
    assert api.writes() == []


def test_ensure_gate_recipes_updates_stages_with_put_when_a_saved_recipe_drifted():
    drifted = {**RETRIEVAL_STAGES, "top_k": 50}
    api = FakeApi([
        {"id": "recipe_1", "kind": "ingestion", "name": "Gate ingestion", "stages": INGESTION_STAGES},
        {"id": "recipe_2", "kind": "retrieval", "name": "Gate retrieval", "stages": drifted},
    ])
    assert _script().ensure_gate_recipes(api, _gate()) == ("recipe_1", "recipe_2")
    writes = api.writes()
    assert len(writes) == 1, writes
    method, path, payload = writes[0]
    assert (method, path) == ("PUT", f"{RECIPES}/recipe_2")
    assert payload["stages"] == RETRIEVAL_STAGES
    assert payload["kind"] == "retrieval"


def test_ensure_gate_recipes_creates_only_the_missing_recipe():
    api = FakeApi([{"id": "recipe_1", "kind": "ingestion", "name": "Gate ingestion", "stages": INGESTION_STAGES}])
    ingestion_id, retrieval_id = _script().ensure_gate_recipes(api, _gate())
    writes = api.writes()
    assert [(m, p) for m, p, _ in writes] == [("POST", RECIPES)]
    assert writes[0][2]["kind"] == "retrieval"
    assert ingestion_id == "recipe_1"
    assert retrieval_id == next(r["id"] for r in api.recipes if r["kind"] == "retrieval")


# load_gate and write_baseline


def test_write_baseline_stores_rounded_metrics_and_keeps_every_other_field(tmp_path):
    path = tmp_path / "gate.json"
    gate = _gate()
    returned = _script().write_baseline(path, gate, {"mrr": 0.912345678, "hit_rate": 0.987654321, "p95_latency_ms": 900})
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["baseline"] == {"mrr": 0.9123, "hit_rate": 0.9877}
    for key in ("dataset", "margin", "ingestion", "retrieval"):
        assert stored[key] == gate[key]
    assert returned == stored


def test_write_baseline_writes_stable_json_with_indent_and_trailing_newline(tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    row = {"mrr": 0.5, "hit_rate": 0.75}
    script = _script()
    script.write_baseline(first, _gate(), row)
    reordered = dict(reversed(list(_gate().items())))
    script.write_baseline(second, reordered, row)
    text = first.read_text(encoding="utf-8")
    assert text.endswith("}\n") and not text.endswith("\n\n")
    assert '\n  "' in text  # indent 2
    assert text == second.read_text(encoding="utf-8"), "key order of the input must not change the file"
    assert "Gate ingestion" in text or "Gate \\u00b7 ingestion" in text


def test_load_gate_round_trips_a_written_baseline(tmp_path):
    path = tmp_path / "gate.json"
    script = _script()
    written = script.write_baseline(path, _gate(), {"mrr": 0.81, "hit_rate": 0.92})
    assert script.load_gate(path) == written


@pytest.mark.parametrize("missing", ["dataset", "margin", "ingestion", "retrieval", "baseline"])
def test_load_gate_refuses_a_file_without_a_required_key_and_names_it(tmp_path, missing):
    gate = _gate()
    del gate[missing]
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(gate), encoding="utf-8")
    with pytest.raises(ValueError, match=missing):
        _script().load_gate(path)


def test_repository_ships_a_gate_file_that_load_gate_accepts():
    gate = _script().load_gate(GATE_FILE)
    assert gate["dataset"] == "bundled"
    assert isinstance(gate["margin"], (int, float))
    assert gate["ingestion"]["name"] and isinstance(gate["ingestion"]["stages"], dict)
    assert gate["retrieval"]["name"] and isinstance(gate["retrieval"]["stages"], dict)
    assert isinstance(gate["baseline"]["mrr"], (int, float))
    assert isinstance(gate["baseline"]["hit_rate"], (int, float))


# Command line


def test_cli_accepts_gate_without_ingestion_or_retrieval_names():
    args = _script().build_parser().parse_args(["--gate"])
    assert args.gate is True
    assert args.update_baseline is False


def test_cli_accepts_update_baseline_together_with_gate():
    args = _script().build_parser().parse_args(["--gate", "--update-baseline"])
    assert args.gate is True and args.update_baseline is True


def test_cli_still_accepts_a_normal_experiment_by_recipe_names():
    args = _script().build_parser().parse_args(["--ingestion", "I1", "--retrieval", "R1", "R2"])
    assert args.ingestion == ["I1"] and args.retrieval == ["R1", "R2"]
    assert args.gate is False


@pytest.mark.parametrize("argv", [[], ["--retrieval", "R1"]])
def test_cli_rejects_a_run_with_neither_gate_nor_ingestion(argv):
    parser = _script().build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(argv)
    assert exc.value.code == 2


def test_cli_rejects_update_baseline_without_gate():
    parser = _script().build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--update-baseline", "--ingestion", "I1", "--retrieval", "R1"])
    assert exc.value.code == 2
