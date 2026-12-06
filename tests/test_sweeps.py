"""Contract tests of the recipe sweep (Issue #9): expand_sweep, Sweeps.create, default repeats, and the sweep route.

Written before the code. The sweep module is imported inside each test, so each test fails on its own.
The recipe store is a real SQLite file in tmp_path; only the model endpoint is a fake.
"""

from __future__ import annotations

import importlib
from http import HTTPStatus

import pytest

from recipes import RecipeNotFound, Recipes, RecipeStore
from recipes.validation import NAME_PATTERN, validate_stages
from tests.test_testbench import GEMMA, FakeEndpoint, connections_with, experiments_for


def _sweeps():
    return importlib.import_module("testbench.sweeps")


def any_model(connection: str):
    """Model lookup: every connection exists and has no model list, so any model id passes."""
    return ()


def ingestion_base(**stages) -> dict:
    return validate_stages("ingestion", {"embedding": {"option": "model", "model": GEMMA}, **stages}, any_model)


def retrieval_base(**stages) -> dict:
    return validate_stages("retrieval", stages, any_model)


def axis(stage: str, param: str, values: list, index: int | None = None) -> dict:
    out = {"stage": stage, "param": param, "values": values}
    if index is not None:
        out["index"] = index
    return out


# -- expand_sweep: combinations, order, labels ---------------------------------------------


def test_expand_sweep_returns_every_combination_with_the_first_axis_slowest():
    base = retrieval_base()
    out = _sweeps().expand_sweep("retrieval", base, [axis("context", "top_k", [4, 6]), axis("cutoff", "min_score", [0.0, 0.2, 0.4])], any_model)
    pairs = [(entry["stages"]["context"]["top_k"], entry["stages"]["cutoff"]["min_score"]) for entry in out]
    assert pairs == [(4, 0.0), (4, 0.2), (4, 0.4), (6, 0.0), (6, 0.2), (6, 0.4)]


def test_expand_sweep_labels_name_every_axis_and_value_in_axis_order():
    base = ingestion_base(chunking={"option": "fixed_size"})
    out = _sweeps().expand_sweep("ingestion", base, [axis("chunking", "size_words", [120, 240])], any_model)
    assert [entry["label"] for entry in out] == ["chunking.size_words=120", "chunking.size_words=240"]
    base = retrieval_base()
    out = _sweeps().expand_sweep("retrieval", base, [axis("context", "top_k", [4, 6]), axis("cutoff", "min_score", [0.1, 0.3])], any_model)
    assert out[1]["label"] == "context.top_k=4, cutoff.min_score=0.3"


def test_expand_sweep_returns_complete_validated_stages_that_keep_the_base_settings():
    # Every other stage and parameter comes from the base; the result passes validate_stages unchanged.
    base = retrieval_base(fusion={"option": "rrf", "k": 30}, context={"option": "set", "top_k": 6, "expansion": "parent"})
    out = _sweeps().expand_sweep("retrieval", base, [axis("context", "top_k", [3, 9])], any_model)
    for entry, top_k in zip(out, (3, 9)):
        assert entry["stages"] == validate_stages("retrieval", entry["stages"], any_model)
        assert entry["stages"]["fusion"] == {"option": "rrf", "k": 30}
        assert entry["stages"]["context"] == {"option": "set", "top_k": top_k, "expansion": "parent"}


def test_expand_sweep_does_not_change_the_base_stages():
    base = retrieval_base()
    before = repr(base)
    _sweeps().expand_sweep("retrieval", base, [axis("context", "top_k", [3, 9])], any_model)
    assert repr(base) == before


def test_expand_sweep_varies_one_reranker_in_the_chain_by_index():
    base = retrieval_base(rerankers=[{"option": "flashrank"}, {"option": "mmr"}])
    out = _sweeps().expand_sweep("retrieval", base, [axis("rerankers", "candidate_pool", [8, 20], index=1)], any_model)
    assert [entry["stages"]["rerankers"][1]["candidate_pool"] for entry in out] == [8, 20]
    assert all(entry["stages"]["rerankers"][0] == base["rerankers"][0] for entry in out)
    assert [entry["label"] for entry in out] == ["rerankers.1.candidate_pool=8", "rerankers.1.candidate_pool=20"]


def test_expand_sweep_allows_exactly_the_maximum_of_27_combinations():
    sweeps = _sweeps()
    assert sweeps.MAX_SWEEP == 27
    base = retrieval_base()
    axes = [axis("context", "top_k", [2, 4, 6]), axis("cutoff", "min_score", [0.0, 0.1, 0.2]), axis("fusion", "k", [10, 60, 120])]
    assert len(sweeps.expand_sweep("retrieval", base, axes, any_model)) == 27


# -- expand_sweep: refusals ------------------------------------------------------------------


def test_sweep_refused_is_a_value_error_so_the_api_answers_400():
    assert issubclass(_sweeps().SweepRefused, ValueError)


def test_expand_sweep_refuses_more_than_27_combinations_and_names_the_count():
    sweeps = _sweeps()
    axes = [axis("context", "top_k", [2, 4, 6, 8]), axis("cutoff", "min_score", [0.0, 0.1, 0.2, 0.3]), axis("fusion", "k", [10, 60, 120, 200])]
    with pytest.raises(sweeps.SweepRefused, match="64"):
        sweeps.expand_sweep("retrieval", retrieval_base(), axes, any_model)


@pytest.mark.parametrize("count", [0, 4])
def test_expand_sweep_refuses_fewer_than_one_or_more_than_three_axes(count):
    sweeps = _sweeps()
    pool = [axis("context", "top_k", [2, 4]), axis("cutoff", "min_score", [0.0, 0.1]), axis("fusion", "k", [10, 60]),
            axis("search", "vector_weight", [0.5, 1.5])]
    with pytest.raises(sweeps.SweepRefused):
        sweeps.expand_sweep("retrieval", retrieval_base(), pool[:count], any_model)


@pytest.mark.parametrize("values", [[4], list(range(1, 12))])
def test_expand_sweep_refuses_an_axis_with_fewer_than_two_or_more_than_ten_values(values):
    sweeps = _sweeps()
    with pytest.raises(sweeps.SweepRefused):
        sweeps.expand_sweep("retrieval", retrieval_base(), [axis("context", "top_k", values)], any_model)


def test_expand_sweep_refuses_duplicate_values_in_one_axis():
    sweeps = _sweeps()
    with pytest.raises(sweeps.SweepRefused, match="context.top_k"):
        sweeps.expand_sweep("retrieval", retrieval_base(), [axis("context", "top_k", [4, 6, 4])], any_model)


def test_expand_sweep_refuses_a_value_outside_the_catalog_limits_and_names_axis_and_value():
    sweeps = _sweeps()
    base = ingestion_base(chunking={"option": "fixed_size"})
    with pytest.raises(sweeps.SweepRefused) as refused:
        sweeps.expand_sweep("ingestion", base, [axis("chunking", "size_words", [120, 5000])], any_model)
    assert "chunking.size_words" in str(refused.value) and "5000" in str(refused.value)


def test_expand_sweep_refuses_a_combination_that_breaks_a_cross_rule():
    # sliding window: overlap must be smaller than size, so size 40 with overlap 60 is invalid
    sweeps = _sweeps()
    base = ingestion_base(chunking={"option": "sliding_window", "size_words": 260, "overlap_words": 60})
    with pytest.raises(sweeps.SweepRefused) as refused:
        sweeps.expand_sweep("ingestion", base, [axis("chunking", "size_words", [40, 300])], any_model)
    assert "chunking.size_words" in str(refused.value) and "40" in str(refused.value)


def test_expand_sweep_refuses_an_unknown_stage_for_the_kind():
    sweeps = _sweeps()
    with pytest.raises(sweeps.SweepRefused, match="chunking"):
        sweeps.expand_sweep("retrieval", retrieval_base(), [axis("chunking", "size_words", [120, 240])], any_model)


def test_expand_sweep_refuses_a_param_the_base_option_does_not_have():
    # structure_aware chunking has size_words only
    sweeps = _sweeps()
    base = ingestion_base(chunking={"option": "structure_aware"})
    with pytest.raises(sweeps.SweepRefused, match="overlap_words"):
        sweeps.expand_sweep("ingestion", base, [axis("chunking", "overlap_words", [10, 20])], any_model)


def test_expand_sweep_refuses_a_reranker_index_the_base_chain_does_not_have():
    sweeps = _sweeps()
    base = retrieval_base(rerankers=[{"option": "mmr"}])
    with pytest.raises(sweeps.SweepRefused, match="rerankers"):
        sweeps.expand_sweep("retrieval", base, [axis("rerankers", "candidate_pool", [8, 12], index=1)], any_model)


def test_expand_sweep_refuses_a_reranker_axis_on_an_empty_chain():
    sweeps = _sweeps()
    with pytest.raises(sweeps.SweepRefused, match="rerankers"):
        sweeps.expand_sweep("retrieval", retrieval_base(), [axis("rerankers", "candidate_pool", [8, 12], index=0)], any_model)


# -- Sweeps.create: saves each combination as a normal recipe -------------------------------


def recipes_on(tmp_path) -> Recipes:
    connections = connections_with(FakeEndpoint(), tmp_path)
    return Recipes(RecipeStore(tmp_path / "r.sqlite"), connections.models, connections.listing)


def ingestion_recipe(recipes: Recipes, name: str = "Structure base") -> dict:
    return recipes.create({"kind": "ingestion", "name": name,
                           "stages": {"embedding": {"option": "model", "model": GEMMA}, "chunking": {"option": "fixed_size"}}})


def test_sweeps_create_saves_one_recipe_per_combination_named_after_the_base(tmp_path):
    recipes = recipes_on(tmp_path)
    base = ingestion_recipe(recipes)
    result = _sweeps().Sweeps(recipes, any_model).create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [120, 240, 360])]})
    assert result["kind"] == "ingestion" and result["base_recipe"] == base["id"]
    assert [item["name"] for item in result["recipes"]] == ["Structure base sweep 1", "Structure base sweep 2", "Structure base sweep 3"]
    assert [item["label"] for item in result["recipes"]] == [f"chunking.size_words={size}" for size in (120, 240, 360)]
    for item, size in zip(result["recipes"], (120, 240, 360)):
        saved = recipes.get(item["id"])
        assert saved["kind"] == "ingestion" and saved["name"] == item["name"]
        assert saved["stages"]["chunking"] == {"option": "fixed_size", "size_words": size}
        assert saved["stages"]["embedding"] == base["stages"]["embedding"]


def test_sweeps_create_keeps_the_base_recipe_unchanged(tmp_path):
    recipes = recipes_on(tmp_path)
    base = ingestion_recipe(recipes)
    _sweeps().Sweeps(recipes, any_model).create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [120, 240])]})
    assert recipes.get(base["id"])["stages"] == base["stages"]


def test_sweeps_create_uses_the_kind_of_a_retrieval_base(tmp_path):
    recipes = recipes_on(tmp_path)
    base = recipes.create({"kind": "retrieval", "name": "R1", "stages": {}})
    result = _sweeps().Sweeps(recipes, any_model).create({"base_recipe": base["id"], "axes": [axis("context", "top_k", [4, 6])]})
    assert result["kind"] == "retrieval"
    assert all(recipes.get(item["id"])["kind"] == "retrieval" for item in result["recipes"])
    assert {recipe["name"] for recipe in recipes.list("retrieval")} == {"R1", "R1 sweep 1", "R1 sweep 2"}


def test_sweeps_create_rerun_updates_the_same_named_recipes_instead_of_failing(tmp_path):
    recipes = recipes_on(tmp_path)
    base = ingestion_recipe(recipes)
    sweeps = _sweeps().Sweeps(recipes, any_model)
    first = sweeps.create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [120, 240])]})
    second = sweeps.create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [300, 400])]})
    assert [item["id"] for item in second["recipes"]] == [item["id"] for item in first["recipes"]]
    assert len(recipes.list("ingestion")) == 3
    assert [recipes.get(item["id"])["stages"]["chunking"]["size_words"] for item in second["recipes"]] == [300, 400]


def test_sweeps_create_truncates_a_long_base_name_so_every_name_fits_60_characters(tmp_path):
    recipes = recipes_on(tmp_path)
    base = ingestion_recipe(recipes, name="A" * 60)
    result = _sweeps().Sweeps(recipes, any_model).create(
        {"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [100, 120, 140, 160, 180, 200, 220, 240, 260, 280])]})
    names = [item["name"] for item in result["recipes"]]
    assert len(names) == 10 and len(set(names)) == 10
    assert all(len(name) <= 60 and NAME_PATTERN.match(name) for name in names)
    assert names[0].endswith(" sweep 1") and names[9].endswith(" sweep 10")


def test_sweeps_create_saves_nothing_when_any_combination_is_invalid(tmp_path):
    # Validation of every combination happens before the first save: no half-written sweep.
    recipes = recipes_on(tmp_path)
    base = ingestion_recipe(recipes)
    sweeps = _sweeps()
    with pytest.raises(sweeps.SweepRefused):
        sweeps.Sweeps(recipes, any_model).create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [120, 5000])]})
    assert [recipe["id"] for recipe in recipes.list()] == [base["id"]]


def test_sweeps_create_refuses_an_unknown_base_recipe(tmp_path):
    recipes = recipes_on(tmp_path)
    with pytest.raises(RecipeNotFound):
        _sweeps().Sweeps(recipes, any_model).create({"base_recipe": "recipe_missing", "axes": [axis("context", "top_k", [4, 6])]})


@pytest.mark.parametrize("payload", [None, [], {"axes": []}, {"base_recipe": "x", "axes": "context.top_k"}])
def test_sweeps_create_refuses_a_malformed_payload(tmp_path, payload):
    recipes = recipes_on(tmp_path)
    sweeps = _sweeps()
    with pytest.raises((sweeps.SweepRefused, RecipeNotFound)):
        sweeps.Sweeps(recipes, any_model).create(payload)


# -- experiments: default repeats when the payload has no repeats key ----------------------


def model_retrieval(runner_recipes: Recipes) -> dict:
    return runner_recipes.create({"kind": "retrieval", "name": "with answer", "stages": {"answer": {"option": "model", "model": GEMMA}}})


def test_experiment_without_repeats_uses_three_when_a_selected_recipe_uses_a_model(tmp_path):
    runner, ing, _ret, *_ = experiments_for(tmp_path)
    ret = model_retrieval(runner._recipes)
    plan = runner._validate({"dataset_id": "bundled", "ingestion_recipes": [ing["id"]], "retrieval_recipes": [ret["id"]]})
    assert plan["payload"]["repeats"] == 3


def test_experiment_without_repeats_uses_one_for_deterministic_recipes(tmp_path):
    runner, ing, ret, *_ = experiments_for(tmp_path)
    plan = runner._validate({"dataset_id": "bundled", "ingestion_recipes": [ing["id"]], "retrieval_recipes": [ret["id"]]})
    assert plan["payload"]["repeats"] == 1


def test_experiment_explicit_repeats_still_wins_over_the_default(tmp_path):
    runner, ing, _ret, *_ = experiments_for(tmp_path)
    ret = model_retrieval(runner._recipes)
    plan = runner._validate({"dataset_id": "bundled", "ingestion_recipes": [ing["id"]], "retrieval_recipes": [ret["id"]], "repeats": 1})
    assert plan["payload"]["repeats"] == 1


@pytest.mark.parametrize("repeats", [0, 6, None, "3", True])
def test_experiment_explicit_repeats_is_still_validated(tmp_path, repeats):
    from testbench.experiments import ExperimentRefused

    runner, ing, ret, *_ = experiments_for(tmp_path)
    with pytest.raises(ExperimentRefused, match="repeats"):
        runner._validate({"dataset_id": "bundled", "ingestion_recipes": [ing["id"]], "retrieval_recipes": [ret["id"]], "repeats": repeats})


# -- HTTP route: POST /api/testbench/sweeps ---------------------------------------------------


class FakeSweeps:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result, self.error, self.seen = result, error, []

    def create(self, payload):
        self.seen.append(payload)
        if self.error is not None:
            raise self.error
        return self.result


class FakeBench:
    def __init__(self, sweeps: FakeSweeps) -> None:
        self.sweeps = sweeps


def post_sweep(bench: FakeBench, payload: dict) -> tuple[HTTPStatus, dict]:
    """Drive BenchHandler.dispatch without a socket: the request body and the response are captured."""
    from bench_api.server import handler_for

    handler = object.__new__(handler_for(bench))  # type: ignore[arg-type]
    handler.path = "/api/testbench/sweeps"
    handler.read_json = lambda: payload  # type: ignore[method-assign]
    sent: list = []
    handler.send_json = lambda body, status=HTTPStatus.OK: sent.append((status, body))  # type: ignore[method-assign]
    handler.dispatch("POST")
    return sent[0]


def test_sweep_route_answers_201_with_the_create_result():
    result = {"kind": "retrieval", "base_recipe": "recipe_a", "recipes": [{"id": "recipe_b", "name": "R1 sweep 1", "label": "context.top_k=4"}]}
    sweeps = FakeSweeps(result=result)
    payload = {"base_recipe": "recipe_a", "axes": [axis("context", "top_k", [4, 6])]}
    status, body = post_sweep(FakeBench(sweeps), payload)
    assert sweeps.seen == [payload]
    assert status == HTTPStatus.CREATED
    assert body == result


def test_sweep_route_answers_400_with_the_refusal_message():
    refused = _sweeps().SweepRefused("context.top_k: 64 combinations, at most 27.")
    status, body = post_sweep(FakeBench(FakeSweeps(error=refused)), {"base_recipe": "recipe_a", "axes": []})
    assert status == HTTPStatus.BAD_REQUEST
    assert body == {"error": "context.top_k: 64 combinations, at most 27."}


def test_a_full_27_recipe_sweep_fits_in_one_experiment():
    # A sweep can make 27 recipes; the experiment limit must accept all of them
    from testbench.experiments import MAX_RECIPES
    from testbench.sweeps import MAX_SWEEP

    assert MAX_RECIPES >= MAX_SWEEP


# -- ownership, leftovers, atomic save, pair cap, labels (review of Issue #9) ---------------


def test_sweeping_a_60_character_sweep_named_recipe_never_touches_the_base(tmp_path):
    recipes = recipes_on(tmp_path)
    base = ingestion_recipe(recipes, name="B" * 52 + " sweep 1")
    assert len(base["name"]) == 60
    result = _sweeps().Sweeps(recipes, any_model).create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [120, 240])]})
    assert base["name"] not in [item["name"] for item in result["recipes"]]
    assert recipes.get(base["id"]) == base


def test_two_long_bases_sharing_a_prefix_get_different_sweep_names(tmp_path):
    recipes = recipes_on(tmp_path)
    first = ingestion_recipe(recipes, name="P" * 58 + "-1")
    second = ingestion_recipe(recipes, name="P" * 58 + "-2")
    sweeps = _sweeps().Sweeps(recipes, any_model)
    one = sweeps.create({"base_recipe": first["id"], "axes": [axis("chunking", "size_words", [120, 240])]})
    two = sweeps.create({"base_recipe": second["id"], "axes": [axis("chunking", "size_words", [300, 400])]})
    assert not {item["name"] for item in one["recipes"]} & {item["name"] for item in two["recipes"]}
    assert len(recipes.list("ingestion")) == 6


def test_a_name_held_by_a_recipe_that_is_not_part_of_the_sweep_is_refused_and_nothing_is_saved(tmp_path):
    recipes = recipes_on(tmp_path)
    base = ingestion_recipe(recipes)
    held = ingestion_recipe(recipes, name="Structure base sweep 2")
    sweeps = _sweeps()
    with pytest.raises(sweeps.SweepRefused, match="Structure base sweep 2"):
        sweeps.Sweeps(recipes, any_model).create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [120, 240])]})
    assert {recipe["id"] for recipe in recipes.list()} == {base["id"], held["id"]}


def test_a_rerun_with_fewer_combinations_deletes_the_extra_sweep_recipes_of_that_base_only(tmp_path):
    recipes = recipes_on(tmp_path)
    base = ingestion_recipe(recipes)
    other = ingestion_recipe(recipes, name="Other")
    sweeps = _sweeps().Sweeps(recipes, any_model)
    sweeps.create({"base_recipe": other["id"], "axes": [axis("chunking", "size_words", [100, 110, 120])]})
    first = sweeps.create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [120, 240, 360, 480])]})
    second = sweeps.create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [150, 250])]})
    names = {recipe["name"] for recipe in recipes.list("ingestion")}
    assert names == {"Structure base", "Other", "Other sweep 1", "Other sweep 2", "Other sweep 3", "Structure base sweep 1", "Structure base sweep 2"}
    assert [item["id"] for item in second["recipes"]] == [item["id"] for item in first["recipes"][:2]]


def test_a_failure_partway_through_the_save_saves_nothing(tmp_path, monkeypatch):
    import recipes.store as store_module

    recipes = recipes_on(tmp_path)
    base = ingestion_recipe(recipes)
    sweeps = _sweeps().Sweeps(recipes, any_model)
    sweeps.create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [120, 240])]})
    before = recipes.list()
    calls = []

    def failing_uuid():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("disk failure")
        return __import__("uuid").uuid4()

    monkeypatch.setattr(store_module.uuid, "uuid4", failing_uuid)
    with pytest.raises(RuntimeError):
        sweeps.create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [10 * n for n in range(12, 17)])]})
    assert recipes.list() == before


def test_a_name_clash_inside_the_store_becomes_a_sweep_refusal(tmp_path, monkeypatch):
    import sqlite3

    recipes = recipes_on(tmp_path)
    base = ingestion_recipe(recipes)

    def clash(*_args):
        raise sqlite3.IntegrityError("UNIQUE constraint failed")

    monkeypatch.setattr(recipes._store, "apply_sweep", clash)
    sweeps = _sweeps()
    with pytest.raises(sweeps.SweepRefused):
        sweeps.Sweeps(recipes, any_model).create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [120, 240])]})


def test_values_are_compared_and_labelled_as_the_catalog_keeps_them():
    sweeps = _sweeps()
    with pytest.raises(sweeps.SweepRefused, match="differ"):
        sweeps.expand_sweep("retrieval", retrieval_base(), [axis("context", "top_k", [4, 4.0])], any_model)
    out = sweeps.expand_sweep("retrieval", retrieval_base(), [axis("context", "top_k", [4.0, 6])], any_model)
    assert out[0]["label"] == "context.top_k=4"


def test_a_sweep_refuses_a_value_that_is_not_a_number():
    sweeps = _sweeps()
    with pytest.raises(sweeps.SweepRefused, match="number"):
        sweeps.expand_sweep("retrieval", retrieval_base(), [axis("context", "expansion", ["none", "parent"])], any_model)


def test_the_label_is_stored_on_the_recipe_and_listed(tmp_path):
    recipes = recipes_on(tmp_path)
    base = ingestion_recipe(recipes)
    result = _sweeps().Sweeps(recipes, any_model).create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [120, 240])]})
    listed = {recipe["id"]: recipe for recipe in recipes.list("ingestion")}
    assert listed[result["recipes"][1]["id"]]["sweep"] == {"base": base["id"], "n": 2, "label": "chunking.size_words=240"}
    assert listed[base["id"]]["sweep"] is None


def test_an_old_recipe_table_without_the_sweep_column_is_migrated(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE testbench_recipes (id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, stages_json TEXT NOT NULL,"
                   " updated_at REAL NOT NULL, UNIQUE(kind, name))")
        db.execute("INSERT INTO testbench_recipes VALUES ('recipe_old', 'retrieval', 'Old', '{}', 1.0)")
    assert RecipeStore(path).get("recipe_old")["sweep"] is None


def test_an_experiment_accepts_27_swept_retrieval_recipes_with_one_ingestion_recipe_and_refuses_28_pairs(tmp_path):
    from testbench.experiments import ExperimentRefused

    runner, ing, ret, *_ = experiments_for(tmp_path)
    recipes = runner._recipes
    axes = [axis("context", "top_k", [2, 4, 6]), axis("cutoff", "min_score", [0.0, 0.1, 0.2]), axis("fusion", "k", [10, 60, 120])]
    swept = _sweeps().Sweeps(recipes, any_model).create({"base_recipe": ret["id"], "axes": axes})
    ids = [item["id"] for item in swept["recipes"]]
    assert len(ids) == 27
    plan = runner._validate({"dataset_id": "bundled", "ingestion_recipes": [ing["id"]], "retrieval_recipes": ids})
    assert len(plan["payload"]["retrieval_recipes"]) == 27
    second = recipes.create({"kind": "ingestion", "name": "Second", "stages": {"embedding": {"option": "model", "model": GEMMA}}})
    with pytest.raises(ExperimentRefused, match="28 pairs"):
        runner._validate({"dataset_id": "bundled", "ingestion_recipes": [ing["id"], second["id"]], "retrieval_recipes": ids[:14]})


def test_the_report_rows_carry_the_sweep_label():
    from testbench.experiments import build_report

    recipes = {"ingestion": [{"id": "i", "name": "I"}],
               "retrieval": [{"id": "a", "name": "A sweep 1", "sweep": {"base": "x", "n": 1, "label": "context.top_k=4"}}, {"id": "b", "name": "B"}]}
    results = [{"ingestion_recipe": "i", "retrieval_recipe": rid, "repeat": 1, "case_id": "q", "metrics": {"mrr": 1.0}, "latency_ms": 5.0} for rid in ("a", "b")]
    rows = {row["retrieval_recipe"]: row for row in build_report(results, recipes, False)["rows"]}
    assert rows["a"]["retrieval_label"] == "context.top_k=4" and "retrieval_label" not in rows["b"]


def test_sweep_route_answers_404_for_an_unknown_base_recipe():
    status, body = post_sweep(FakeBench(FakeSweeps(error=RecipeNotFound('No recipe has the id "recipe_x".'))), {"base_recipe": "recipe_x", "axes": []})
    assert status == HTTPStatus.NOT_FOUND
    assert "recipe_x" in body["error"]


def test_hand_edited_sweep_recipe_leaves_the_sweep_and_is_never_overwritten(tmp_path):
    # A recipe the owner edits by hand becomes theirs: the next sweep of the same base refuses its name, never overwrites it
    recipes = recipes_on(tmp_path)
    base = ingestion_recipe(recipes)
    sweeps = _sweeps().Sweeps(recipes, any_model)
    first = sweeps.create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [120, 240])]})
    edited = recipes.get(first["recipes"][0]["id"])
    stages = {**edited["stages"], "chunking": {"option": "fixed_size", "size_words": 99}}
    recipes.update(edited["id"], {"kind": "ingestion", "name": edited["name"], "stages": stages})
    assert recipes.get(edited["id"])["sweep"] is None
    with pytest.raises(_sweeps().SweepRefused, match="sweep 1"):
        sweeps.create({"base_recipe": base["id"], "axes": [axis("chunking", "size_words", [120, 240])]})
    assert recipes.get(edited["id"])["stages"]["chunking"]["size_words"] == 99
