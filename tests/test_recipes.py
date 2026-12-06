"""Contract tests of nimbus.eval.recipes: catalog -> save -> valid -> write."""

from __future__ import annotations

import pytest

from recipes import RecipeNotFound, RecipeRefused, Recipes, RecipeStore

MODELS = {"default": (), "lmstudio": ("gemma-4-e4b-it", "text-embedding-embeddinggemma-2")}
GEMMA = {"connection": "lmstudio", "model": "gemma-4-e4b-it"}
EMBED = {"connection": "lmstudio", "model": "text-embedding-embeddinggemma-2"}


def make(tmp_path):
    connections = [{"name": "lmstudio", "models": list(MODELS["lmstudio"])}]
    return Recipes(RecipeStore(tmp_path / "runtime.sqlite"), MODELS.get, lambda: connections)


def ingestion(**stages):
    return {"kind": "ingestion", "name": "Gemma enrich", "stages": {"embedding": {"option": "model", "model": EMBED}, **stages}}


def retrieval(**stages):
    return {"kind": "retrieval", "name": "Hybrid + FlashRank", "stages": stages}


def test_recipes_catalog_lists_every_model_stage_and_connection_models(tmp_path):
    # recipes.catalog: every stage, its options, and which options use a model; model ids come from each connection
    catalog = make(tmp_path).catalog()
    ingestion_ids = [stage["id"] for stage in catalog["ingestion_stages"]]
    retrieval_ids = [stage["id"] for stage in catalog["retrieval_stages"]]
    assert ingestion_ids == ["extraction", "cleaning", "chunking", "summary", "keywords", "questions", "embedded_text", "embedding", "stores"]
    assert retrieval_ids == ["policy", "mode", "transform", "search", "fusion", "graph_expansion", "rerankers", "cutoff", "context", "answer", "judge"]
    chunkers = next(stage for stage in catalog["ingestion_stages"] if stage["id"] == "chunking")["options"]
    assert len(chunkers) == 13, "11 Nimbus strategies plus 2 LangChain splitters"
    rerankers = next(stage for stage in catalog["retrieval_stages"] if stage["id"] == "rerankers")
    assert {option["id"]: option["uses_model"] for option in rerankers["options"]} == {"llm": True, "mmr": False, "api": False, "flashrank": False}
    assert {"connection": "lmstudio", "model": "gemma-4-e4b-it"} in catalog["models"]


def test_recipes_write_fills_every_stage_with_its_default(tmp_path):
    # recipes.write output: the saved recipe holds every stage, with catalog defaults for the ones not sent
    saved = make(tmp_path).create(ingestion())
    assert set(saved["stages"]) == {"extraction", "cleaning", "chunking", "summary", "keywords", "questions", "embedded_text", "embedding", "stores"}
    assert saved["stages"]["chunking"] == {"option": "structure_aware", "size_words": 360}
    assert saved["stages"]["stores"] == {"option": "selected", "databases": ["vector", "graph", "sql"]}
    assert saved["id"].startswith("recipe_")


def test_recipes_valid_refuses_an_option_outside_the_catalog(tmp_path):
    # recipes.valid: branch "otherwise" for an unknown option
    with pytest.raises(RecipeRefused, match="chunking: option must be one of"):
        make(tmp_path).create(ingestion(chunking={"option": "magic"}))


def test_recipes_valid_refuses_a_parameter_the_option_does_not_have(tmp_path):
    # recipes.valid: a parameter that is not in the catalog for that option
    with pytest.raises(RecipeRefused, match="sentence has no parameter overlap_words"):
        make(tmp_path).create(ingestion(chunking={"option": "sentence", "overlap_words": 10}))


@pytest.mark.parametrize(("stages", "message"), [
    ({"questions": {"option": "model", "model": GEMMA, "count": 6}}, "questions.count must be from 1 to 5"),
    ({"chunking": {"option": "fixed_size", "size_words": 10}}, "size_words must be from 20 to 2000"),
    ({"chunking": {"option": "fixed_size", "size_words": 200.5}}, "must be a whole number"),
])
def test_recipes_valid_refuses_a_value_outside_its_limits(tmp_path, stages, message):
    # recipes.valid: every parameter inside its limits; nothing is clamped silently
    with pytest.raises(RecipeRefused, match=message):
        make(tmp_path).create(ingestion(**stages))


def test_recipes_valid_refuses_overlap_not_smaller_than_size(tmp_path):
    # catalog note: overlap must be smaller than the size
    with pytest.raises(RecipeRefused, match="overlap_words must be smaller than size_words"):
        make(tmp_path).create(ingestion(chunking={"option": "sliding_window", "size_words": 100, "overlap_words": 100}))


@pytest.mark.parametrize(("model", "message"), [
    (None, "transform.model is required"),
    ({"connection": "absent", "model": "x"}, 'no connection is named "absent"'),
    ({"connection": "lmstudio", "model": "not-loaded"}, 'has no model "not-loaded"'),
])
def test_recipes_valid_refuses_a_bad_model_reference(tmp_path, model, message):
    # recipes.catalog: every model stage names a model reference to a saved connection
    stage = {"option": "rewrite"} if model is None else {"option": "rewrite", "model": model}
    with pytest.raises(RecipeRefused, match=message):
        make(tmp_path).create(retrieval(transform=stage))


def test_recipes_valid_accepts_any_model_id_when_the_connection_has_no_list(tmp_path):
    # connections.probe failure: an endpoint without a model list takes model ids typed by hand
    saved = make(tmp_path).create(retrieval(transform={"option": "hyde", "model": {"connection": "default", "model": "typed-by-hand"}}))
    assert saved["stages"]["transform"]["model"] == {"connection": "default", "model": "typed-by-hand"}


def test_recipes_valid_limits_the_reranker_chain_to_three(tmp_path):
    # rank.rerank: chain length 0 to 3
    chain = [{"option": "mmr"}, {"option": "flashrank"}, {"option": "llm", "model": GEMMA}, {"option": "api"}]
    with pytest.raises(RecipeRefused, match="at most 3 entries"):
        make(tmp_path).create(retrieval(rerankers=chain))
    saved = make(tmp_path).create(retrieval(rerankers=chain[:3]))
    assert [item["option"] for item in saved["stages"]["rerankers"]] == ["mmr", "flashrank", "llm"]


def test_recipes_valid_refuses_an_empty_store_set(tmp_path):
    # Detail stores: any non-empty set of vector, graph, and sql
    with pytest.raises(RecipeRefused, match="non-empty list"):
        make(tmp_path).create(ingestion(stores={"option": "selected", "databases": []}))


def test_recipes_write_refuses_a_duplicate_name_of_the_same_kind(tmp_path):
    # recipes.write: saves the recipe under its name; a name is unique for each kind
    recipes = make(tmp_path)
    recipes.create(retrieval())
    with pytest.raises(RecipeRefused, match="exists"):
        recipes.create(retrieval())
    assert recipes.create({"kind": "ingestion", "name": "Hybrid + FlashRank", "stages": ingestion()["stages"]})["kind"] == "ingestion"


def test_recipes_refused_recipe_is_not_written(tmp_path):
    # recipes.valid: a refused draft never reaches recipes.write
    recipes = make(tmp_path)
    with pytest.raises(RecipeRefused):
        recipes.create(retrieval(cutoff={"option": "relative", "min_score": 2}))
    assert recipes.list() == []


def test_recipes_update_keeps_the_id_and_delete_refuses_unknown(tmp_path):
    # PUT and DELETE /api/testbench/recipes/{id}
    recipes = make(tmp_path)
    saved = recipes.create(retrieval())
    changed = recipes.update(saved["id"], retrieval(context={"option": "set", "top_k": 10}))
    assert changed["id"] == saved["id"] and changed["stages"]["context"]["top_k"] == 10
    recipes.delete(saved["id"])
    with pytest.raises(RecipeNotFound):
        recipes.delete(saved["id"])
