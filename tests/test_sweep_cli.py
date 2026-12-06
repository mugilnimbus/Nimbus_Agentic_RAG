"""Contract tests of the sweep options of scripts/run_experiment.py (Issue #9): --sweep-base, --vary, and parse_vary."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("run_experiment_sweep_under_test", ROOT / "scripts" / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse(argv: list[str]) -> argparse.Namespace:
    return _script().build_parser().parse_args(argv)


def refusal(argv: list[str], capsys) -> str:
    """Parse argv, expect the parser to exit with an error, and return its message."""
    with pytest.raises(SystemExit) as exited:
        parse(argv)
    assert exited.value.code == 2
    return capsys.readouterr().err


VARY_SIZE = ["--vary", "chunking.size_words=120,240,360"]
VARY_TOP_K = ["--vary", "context.top_k=4,6"]


# -- build_parser: options that belong together --------------------------------------------


def test_parser_accepts_an_ingestion_sweep_base_with_repeated_vary_and_retrieval_names():
    args = parse(["--sweep-base", "Structure base", *VARY_SIZE, *VARY_TOP_K, "--retrieval", "R1", "R2"])
    assert args.sweep_base == "Structure base"
    assert len(args.vary) == 2
    assert args.retrieval == ["R1", "R2"] and not args.ingestion


def test_parser_accepts_a_retrieval_sweep_base_with_ingestion_names():
    args = parse(["--sweep-base", "R1", *VARY_TOP_K, "--ingestion", "Structure base"])
    assert args.sweep_base == "R1" and len(args.vary) == 1
    assert args.ingestion == ["Structure base"] and not args.retrieval


def test_parser_refuses_vary_without_a_sweep_base(capsys):
    err = refusal([*VARY_SIZE, "--ingestion", "I", "--retrieval", "R"], capsys)
    assert "unrecognized" not in err
    assert "--sweep-base" in err


def test_parser_refuses_a_sweep_base_without_vary(capsys):
    err = refusal(["--sweep-base", "Structure base", "--retrieval", "R1"], capsys)
    assert "unrecognized" not in err
    assert "--vary" in err


def test_parser_refuses_a_sweep_base_together_with_the_gate(capsys):
    err = refusal(["--sweep-base", "Structure base", *VARY_SIZE, "--gate"], capsys)
    assert "unrecognized" not in err
    assert "--gate" in err and "--sweep-base" in err


def test_parser_without_a_sweep_still_needs_both_recipe_lists(capsys):
    # Regression guard: the sweep options must not loosen the plain experiment rule.
    err = refusal(["--retrieval", "R1"], capsys)
    assert "--ingestion" in err


# -- parse_vary: one --vary value -> one sweep axis -------------------------------------------


def test_parse_vary_reads_stage_param_and_whole_numbers_as_int():
    out = _script().parse_vary("chunking.size_words=120,240,360")
    assert out == {"stage": "chunking", "param": "size_words", "values": [120, 240, 360]}
    assert all(type(value) is int for value in out["values"])


def test_parse_vary_reads_a_reranker_index_as_an_int():
    out = _script().parse_vary("rerankers.0.candidate_pool=8,12")
    assert out == {"stage": "rerankers", "param": "candidate_pool", "index": 0, "values": [8, 12]}
    assert type(out["index"]) is int


def test_parse_vary_reads_decimals_as_float():
    out = _script().parse_vary("search.vector_weight=0.5,1.5")
    assert out["values"] == [0.5, 1.5]
    assert all(type(value) is float for value in out["values"])


def test_parse_vary_keeps_text_values_as_strings():
    out = _script().parse_vary("context.expansion=none,parent")
    assert out == {"stage": "context", "param": "expansion", "values": ["none", "parent"]}


def test_parse_vary_mixes_numbers_and_strings_value_by_value():
    out = _script().parse_vary("fusion.k=10,60.5,auto")
    assert out["values"] == [10, 60.5, "auto"]
    assert [type(value) for value in out["values"]] == [int, float, str]


@pytest.mark.parametrize("text", ["chunking=120,240", "chunking.size_words", "chunking.size_words=", ".size_words=1,2", "rerankers.x.candidate_pool=8,12"])
def test_parse_vary_refuses_malformed_text(text):
    with pytest.raises((ValueError, argparse.ArgumentTypeError)):
        _script().parse_vary(text)


# -- main: the sweep flow with a fake api -----------------------------------------------------


class FakeApi:
    """Answers the test bench routes the sweep flow calls and records every call."""

    def __init__(self, recipes: list[dict], sweep_names: tuple[str, ...] = ("Base sweep 1", "Base sweep 2")) -> None:
        self.recipes, self.sweep_names, self.calls = recipes, sweep_names, []

    def json(self, method: str, path: str, payload: dict | None = None) -> dict:
        self.calls.append((method, path, payload))
        if (method, path) == ("GET", "/api/testbench/recipes"):
            return {"recipes": self.recipes}
        if (method, path) == ("POST", "/api/testbench/sweeps"):
            items = [{"id": f"sw{n}", "name": name, "label": f"context.top_k={n}"} for n, name in enumerate(self.sweep_names, start=1)]
            return {"kind": "retrieval", "base_recipe": payload["base_recipe"], "recipes": items}
        if (method, path) == ("POST", "/api/testbench/experiments"):
            return {"experiment": {"id": "exp_1"}}
        if (method, path) == ("GET", "/api/testbench/experiments/exp_1"):
            row = {"ingestion_name": "I1", "retrieval_name": "Base sweep 1", "mrr": 0.9, "p95_latency_ms": 100, "mrr_spread": 0.0}
            return {"experiment": {"id": "exp_1", "status": "complete", "report": {"metrics": ["mrr"], "rows": [row]}}}
        raise AssertionError(f"Unexpected call {method} {path}")

    def posted(self, path: str) -> dict:
        return next(payload for method, called, payload in self.calls if method == "POST" and called == path)


RECIPES = [{"id": "i1", "kind": "ingestion", "name": "I1"}, {"id": "r1", "kind": "retrieval", "name": "Base"},
           {"id": "i2", "kind": "ingestion", "name": "Base"}]


def run_main(monkeypatch, tmp_path, api: FakeApi, argv: list[str]) -> int:
    script = _script()
    monkeypatch.setattr(script, "BenchApi", lambda base_url: api)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    return script.main(["--base-url", "http://x", *argv])


def test_main_sweeps_a_retrieval_base_and_starts_the_experiment_with_the_new_recipes(monkeypatch, tmp_path, capsys):
    api = FakeApi(RECIPES)
    assert run_main(monkeypatch, tmp_path, api, ["--sweep-base", "Base", *VARY_TOP_K, "--ingestion", "I1"]) == 0
    assert api.posted("/api/testbench/sweeps") == {"base_recipe": "r1", "axes": [{"stage": "context", "param": "top_k", "values": [4, 6]}]}
    started = api.posted("/api/testbench/experiments")
    assert started["ingestion_recipes"] == ["i1"] and started["retrieval_recipes"] == ["sw1", "sw2"]
    assert "Written to" in capsys.readouterr().out


def test_main_sweeps_an_ingestion_base_with_the_named_retrieval_recipes(monkeypatch, tmp_path):
    api = FakeApi(RECIPES + [{"id": "r2", "kind": "retrieval", "name": "R2"}])
    assert run_main(monkeypatch, tmp_path, api, ["--sweep-base", "Base", *VARY_SIZE, "--retrieval", "R2"]) == 0
    assert api.posted("/api/testbench/sweeps")["base_recipe"] == "i2"
    started = api.posted("/api/testbench/experiments")
    assert started["ingestion_recipes"] == ["sw1", "sw2"] and started["retrieval_recipes"] == ["r2"]


def test_main_leaves_repeats_out_unless_given(monkeypatch, tmp_path):
    api = FakeApi(RECIPES)
    run_main(monkeypatch, tmp_path, api, ["--sweep-base", "Base", *VARY_TOP_K, "--ingestion", "I1"])
    assert "repeats" not in api.posted("/api/testbench/experiments")
    api = FakeApi(RECIPES)
    run_main(monkeypatch, tmp_path, api, ["--sweep-base", "Base", *VARY_TOP_K, "--ingestion", "I1", "--repeats", "2"])
    assert api.posted("/api/testbench/experiments")["repeats"] == 2


def test_main_leaves_repeats_out_of_a_plain_experiment(monkeypatch, tmp_path):
    api = FakeApi(RECIPES)
    run_main(monkeypatch, tmp_path, api, ["--ingestion", "I1", "--retrieval", "Base"])
    assert "repeats" not in api.posted("/api/testbench/experiments")


def test_main_stops_before_the_sweep_when_the_base_recipe_is_unknown(monkeypatch, tmp_path):
    api = FakeApi(RECIPES)
    with pytest.raises(SystemExit, match="Nope"):
        run_main(monkeypatch, tmp_path, api, ["--sweep-base", "Nope", *VARY_TOP_K, "--ingestion", "I1"])
    assert not any(path == "/api/testbench/sweeps" for _method, path, _payload in api.calls)


@pytest.mark.parametrize("both", [[], ["--ingestion", "I1", "--retrieval", "R1"]])
def test_parser_refuses_a_sweep_base_without_exactly_one_other_side(both, capsys):
    err = refusal(["--sweep-base", "Base", *VARY_TOP_K, *both], capsys)
    assert "--ingestion" in err and "--retrieval" in err


def test_parse_vary_reads_exponent_floats_and_raises_argument_type_error():
    assert _script().parse_vary("search.vector_weight=1e3,0.5")["values"] == [1000.0, 0.5]
    with pytest.raises(argparse.ArgumentTypeError):
        _script().parse_vary("chunking=120")


def test_main_resolves_the_other_side_before_it_saves_the_sweep(monkeypatch, tmp_path):
    api = FakeApi(RECIPES)
    with pytest.raises(SystemExit, match="Missing"):
        run_main(monkeypatch, tmp_path, api, ["--sweep-base", "Base", *VARY_TOP_K, "--ingestion", "Missing"])
    assert not any(path == "/api/testbench/sweeps" for _method, path, _payload in api.calls)
