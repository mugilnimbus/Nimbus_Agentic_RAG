"""Contract tests for nimbus.app.answer.retrieve, the comparable retrieval pipeline."""

import json

import httpx
import pytest

from retrieval.fusion import fuse, reciprocal_rank_fusion, weighted_fusion
from retrieval.plan import RetrievalPlan, retrieval_plan
from retrieval.query_transform import untransformed
from retrieval.reranker import ApiReranker, mmr_rerank
from retrieval.service import MetadataFirstRetriever
from storage.metadata import content_query_tokens


def branch(name: str, *pairs: tuple[str, float]) -> dict:
    return {"name": name, "results": [{"unit_id": unit_id, "score": score} for unit_id, score in pairs]}


# -- fuse --------------------------------------------------------------------
def test_fuse_rrf_rewards_units_ranked_well_by_several_branches():
    # retrieve.fuse: reciprocal rank fusion sums 1 / (k + rank) over branches
    fused = reciprocal_rank_fusion([branch("a", ("x", 0.9), ("y", 0.1)), branch("b", ("y", 50.0), ("z", 1.0))], k=60)
    assert [item["unit_id"] for item in fused] == ["y", "x", "z"]
    assert fused[0]["score"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0]["branches"] == ["a", "b"]


def test_fuse_rrf_ignores_raw_score_scale():
    # retrieve.fuse: a branch with large raw scores cannot dominate under RRF
    fused = reciprocal_rank_fusion([branch("big", ("x", 1000.0)), branch("small", ("y", 0.9))])
    assert fused[0]["score"] == fused[1]["score"]


def test_fuse_weighted_normalizes_each_branch_to_unit_range():
    # retrieve.fuse: weighted fusion scales each branch with min-max before adding
    fused = weighted_fusion([branch("a", ("x", 10.0), ("y", 5.0)), branch("b", ("y", 0.2), ("x", 0.1))])
    assert {item["unit_id"]: item["score"] for item in fused} == {"x": 1.0, "y": 1.0}


def test_fuse_refuses_an_unknown_method():
    # retrieve.fuse: only rrf, weighted, and legacy exist
    with pytest.raises(ValueError, match="Unknown fusion"):
        fuse([], "sum", "query")


def test_fuse_keeps_content_from_a_content_branch():
    # retrieve.context: content found by a content branch is carried forward, not read twice
    fused = reciprocal_rank_fusion([
        {"name": "metadata_sql", "results": [{"unit_id": "x", "score": 1.0, "title": "X"}]},
        {"name": "content_sql", "results": [{"unit_id": "x", "score": 2.0, "content": "full text"}]},
    ])
    assert fused[0]["content"] == "full text" and fused[0]["title"] == "X"


# -- plan ----------------------------------------------------------------------
def test_plan_refuses_unknown_choices():
    # retrieval.plan: an unknown value is an error, not a silent default
    with pytest.raises(ValueError, match="search_scope must be one of"):
        retrieval_plan({"search_scope": "everything"})


def test_plan_reads_the_older_boolean_graph_expansion_setting():
    # retrieval.plan: true / false from older settings map to auto / off
    assert retrieval_plan({"graph_expansion": True}).graph_expansion == "auto"
    assert retrieval_plan({"graph_expansion": False}).graph_expansion == "off"


def test_plan_run_overrides_win_over_saved_settings():
    # retrieval.plan: evaluation run overrides replace saved settings
    plan = retrieval_plan({"fusion": "rrf", "top_k": 6}, overrides={"fusion": "legacy", "top_k": 3})
    assert (plan.fusion, plan.top_k) == ("legacy", 3)


# -- rerank ----------------------------------------------------------------------
def test_rerank_mmr_with_lambda_one_keeps_the_fused_order():
    # retrieve.rerank: MMR with lambda 1.0 is pure relevance
    pool = [{"unit_id": "a", "score": 3, "content": "same words here"},
            {"unit_id": "b", "score": 2, "content": "same words here"},
            {"unit_id": "c", "score": 1, "content": "different topic entirely"}]
    assert [item["unit_id"] for item in mmr_rerank(pool, 3, 1.0)] == ["a", "b", "c"]


def test_rerank_mmr_prefers_a_diverse_unit_over_a_duplicate():
    # retrieve.rerank: MMR with a low lambda moves a near-duplicate down
    pool = [{"unit_id": "a", "score": 3, "content": "alpha beta gamma delta"},
            {"unit_id": "b", "score": 2.9, "content": "alpha beta gamma delta"},
            {"unit_id": "c", "score": 1, "content": "omega sigma theta kappa"}]
    assert [item["unit_id"] for item in mmr_rerank(pool, 2, 0.5)][:2] == ["a", "c"]


def test_rerank_api_orders_by_relevance_score():
    # retrieve.rerank: the rerank API's scores set the order (Cohere-style response)
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/v1/rerank" and body["documents"] == ["one", "two"]
        return httpx.Response(200, json={"results": [{"index": 1, "relevance_score": 0.9},
                                                     {"index": 0, "relevance_score": 0.1}]})

    reranker = ApiReranker("http://rerank/v1", "m", "", transport=httpx.MockTransport(handler))
    ranked = reranker.rerank("q", [{"unit_id": "a", "content": "one"}, {"unit_id": "b", "content": "two"}])
    assert [item["unit_id"] for item in ranked] == ["b", "a"]


def test_rerank_api_http_error_is_raised_so_the_retriever_can_fail_open():
    # retrieve.rerank failure: an API error is reported, never hidden as a ranking
    reranker = ApiReranker("http://rerank", "m", "", transport=httpx.MockTransport(lambda _r: httpx.Response(503)))
    with pytest.raises(RuntimeError, match="HTTP 503"):
        reranker.rerank("q", [{"unit_id": "a"}, {"unit_id": "b"}])


def test_content_query_tokens_are_safe_for_full_text_engines():
    # retrieve.search: full-text terms are alphanumeric, lowercase, and free of stopwords
    assert content_query_tokens('What is "Orchid-Relay" v2.1 (port)?') == ["orchid", "relay", "v2", "port"]


# -- search, fuse, and read with a plan ---------------------------------------
class PlanStore:
    """Stands in for the three databases behind MetadataStore."""

    class Vectors:
        @staticmethod
        def search(_query, _limit):
            return [{"unit_id": "m1", "score": 0.9, "asset_id": "a", "title": "Meta one", "store_refs": {"sql": {}}}]

    metadata_vectors = Vectors()

    def __init__(self) -> None:
        self.fetched: list[str] = []

    @staticmethod
    def search_graph_metadata(_query, _limit):
        return []

    @staticmethod
    def search_sql_metadata(_query, _limit):
        return []

    @staticmethod
    def search_content_vector(_query, _limit):
        return [{"unit_id": "c1", "score": 0.8, "content": "content one"}]

    @staticmethod
    def search_content_graph(_query, _limit):
        raise RuntimeError("index missing")

    @staticmethod
    def search_content_sql(_query, _limit):
        return [{"unit_id": "c1", "score": 3.0, "content": "content one"}]

    @staticmethod
    def metadata_for_units(unit_ids):
        return {unit_id: {"unit_id": unit_id, "asset_id": "a", "title": "Content one", "store_refs": {"sql": {}}}
                for unit_id in unit_ids}

    def fetch_detail(self, metadata, max_rows=100, databases=None):
        self.fetched.append(metadata["unit_id"])
        return f"detail {metadata['unit_id']}"

    @staticmethod
    def related_units(unit_ids, relation):
        return {"c1": [{"unit_id": "c0", "before": True, "store_refs": {"sql": {}}}]}

    @staticmethod
    def asset(_asset_id):
        return {"name": "Asset A"}


def search_fuse_read(store, plan: RetrievalPlan):
    """Runs the retriever stages in the order of the retrieval graph: search, fuse, attach metadata, read."""
    retriever = MetadataFirstRetriever(store)
    pool = max(plan.top_k * 2, 8)
    branches = retriever.branch_search(untransformed("q"), plan, pool)
    candidates = retriever.attach_metadata(fuse(branches, plan.fusion, "q", plan.rrf_k), pool)
    return branches, retriever.read_units(candidates[:plan.top_k], plan)


def test_search_hybrid_fuses_metadata_and_content_branches():
    # retrieve.search + fuse: hybrid scope runs metadata and content branches, and RRF ranks c1 first
    store = PlanStore()
    _branches, units = search_fuse_read(store, RetrievalPlan(top_k=2))
    assert [unit.unit_id for unit in units] == ["c1", "m1"]


def test_search_a_failing_branch_does_not_stop_the_others():
    # retrieve.search: one failing branch is recorded, and the rest still return results
    branches, _units = search_fuse_read(PlanStore(), RetrievalPlan(top_k=2))
    statuses = {branch["name"]: branch["status"] for branch in branches}
    assert statuses["content_graph"] == "error" and statuses["content_sql"] == "success"


def test_search_does_not_reread_content_that_a_content_branch_returned():
    # retrieve.context rule: content found by a content branch is not read twice
    store = PlanStore()
    search_fuse_read(store, RetrievalPlan(top_k=2))
    assert store.fetched == ["m1"]


def test_search_neighbor_expansion_puts_the_previous_chunk_first():
    # retrieve.context: neighbors adds the previous chunk before the selected one
    plan = RetrievalPlan(top_k=1, databases=("sql",), search_scope="content", context_expansion="neighbors")
    _branches, units = search_fuse_read(PlanStore(), plan)
    assert units[0].text.endswith("detail c0\n\ncontent one")


def test_prune_deletes_only_the_asset_points_outside_the_keep_list():
    # ingest.index: a re-ingestion removes the asset's old points, and keeps the new ones
    from storage.metadata import QdrantProjection

    sent: list[tuple] = []
    projection = QdrantProjection("http://qdrant", "details", lambda _text: [0.0])
    projection.request = lambda method, path, body=None, **_kwargs: sent.append((method, path, body)) or {}  # type: ignore[method-assign]
    projection.delete_asset_units_except("asset_a", ["u1", "u2"])
    projection.delete_asset_units_except("asset_a", [])
    keep_filter, all_filter = sent[0][2]["filter"], sent[1][2]["filter"]
    assert keep_filter["must"] == [{"key": "asset_id", "match": {"value": "asset_a"}}]
    assert keep_filter["must_not"] == [{"key": "unit_id", "match": {"any": ["u1", "u2"]}}]
    assert "must_not" not in all_filter, "an empty keep list removes every point of the asset"
