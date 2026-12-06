"""nimbus.app.answer.retrieve for the test bench: one LangGraph state graph, every stage set by one retrieval recipe.

transform -> search -> fuse -> (graph_gate) -> expand -> rank.chain <-> rank.rerank -> rank.cutoff -> context
"""

from __future__ import annotations

import time
from typing import Any, Callable, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from connections import ModelConnections, ModelRef, StructuredOutputFailed
from retrieval.fusion import fuse
from retrieval.plan import RetrievalPlan
from retrieval.query_transform import QuerySet, untransformed
from retrieval.reranker import ApiReranker, mmr_rerank
from pipelines.rerankers import Bm25Index, FlashRankReranker, llm_score_rerank

STRUCTURAL_WORDS = ("depends", "dependency", "calls", "references", "parent", "child", "related", "causes", "solves")


class Rewrite(BaseModel):
    query: str = Field(min_length=2, max_length=400, description="A short search query")


class Variants(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=5, description="Different search queries")


class Hyde(BaseModel):
    passage: str = Field(min_length=20, max_length=2000, description="A short passage that would answer the question")


class RetrieveState(TypedDict, total=False):
    query: str
    stages: dict
    plan: RetrievalPlan
    query_set: QuerySet
    branches: list[dict]
    candidates: list[dict]
    step: int
    scored_by: str
    sources: list[dict]
    trace: list[dict]
    timings: dict[str, float]


class RecipeRetrieval:
    """Runs one query through the retrieval graph with the stages of one retrieval recipe."""

    def __init__(
        self,
        retriever,
        store,
        connections: ModelConnections,
        bm25: Bm25Index,
        flashrank: FlashRankReranker,
        api_reranker: ApiReranker,
    ) -> None:
        self._retriever = retriever
        self._store = store
        self._connections = connections
        self._bm25 = bm25
        self._flashrank = flashrank
        self._api = api_reranker
        graph = StateGraph(RetrieveState)
        for name in ("transform", "search", "fuse", "expand", "rerank", "cutoff", "context"):
            graph.add_node(name, cast(Any, self._timed(name, getattr(self, f"_{name}"))))
        graph.add_edge(START, "transform")
        graph.add_edge("transform", "search")
        graph.add_edge("search", "fuse")
        graph.add_conditional_edges("fuse", self._graph_gate, {"expand": "expand", "otherwise": "chain"})
        graph.add_node("chain", cast(Any, lambda state: {}))
        graph.add_edge("expand", "chain")
        graph.add_conditional_edges("chain", self._chain, {"reranker left": "rerank", "otherwise": "cutoff"})
        graph.add_edge("rerank", "chain")
        graph.add_edge("cutoff", "context")
        graph.add_edge("context", END)
        self._graph = graph.compile()

    def retrieve(self, query: str, recipe: dict) -> dict:
        stages = recipe["stages"]
        state = self._graph.invoke(
            {"query": query, "stages": stages, "plan": plan_for(stages), "step": 0, "trace": [], "timings": {}},
            {"recursion_limit": 40},
        )
        return {"sources": state.get("sources", []), "trace": state.get("trace", []), "timings_ms": state.get("timings", {}),
                "queries": {"lexical": list(state["query_set"].lexical), "dense": list(state["query_set"].dense),
                            "transform": state["query_set"].transform, "status": state["query_set"].status}}

    @staticmethod
    def _timed(name: str, node: Callable[[RetrieveState], dict]) -> Callable[[RetrieveState], dict]:
        def run(state: RetrieveState) -> dict:
            started = time.perf_counter()
            update = node(state)
            timings = dict(state.get("timings") or {})
            timings[name] = round(timings.get(name, 0.0) + (time.perf_counter() - started) * 1000, 3)
            return {**update, "timings": timings}
        return run

    def _transform(self, state: RetrieveState) -> dict:
        """retrieve.transform: none, rewrite, multi-query, or HyDE. A model error falls back to the original query."""
        query, stage = state["query"], state["stages"]["transform"]
        option = stage["option"]
        if option == "none":
            return {"query_set": untransformed(query)}
        ref = ModelRef(**stage["model"])
        try:
            if option == "rewrite":
                value = self._connections.structured(ref, Rewrite, [("user", f"Rewrite this question as a short search query: {query}")]).query
                query_set = QuerySet(query, (value,), (value,), option)
            elif option == "multi_query":
                count = int(stage["count"])
                variants = self._connections.structured(ref, Variants, [("user", f"Write {count} different search queries for: {query}")]).queries[:count]
                values = tuple(dict.fromkeys([query, *variants]))
                query_set = QuerySet(query, values, values, option)
            else:
                passage = self._connections.structured(ref, Hyde, [("user", f"Write a short passage that answers: {query}")]).passage
                query_set = QuerySet(query, (query,), (passage,), option)  # HyDE text feeds only the dense branches
        except StructuredOutputFailed as exc:
            query_set = untransformed(query, option, str(exc))
        return {"query_set": query_set}

    def _search(self, state: RetrieveState) -> dict:
        """retrieve.search: every selected branch in parallel, plus the BM25 branch when the recipe turns it on."""
        plan = state["plan"]
        limit = candidate_pool(state["stages"])
        branches = self._retriever.branch_search(state["query_set"], plan, limit)
        if state["stages"]["search"]["bm25"]:
            for index, text in enumerate(state["query_set"].lexical):
                started = time.perf_counter()
                branches.append({"name": "bm25" if index == 0 else f"bm25_{index + 1}", "query": text,
                                 "results": self._bm25.search(text, max(limit * 2, 20)), "status": "success", "error": "",
                                 "duration_ms": round((time.perf_counter() - started) * 1000, 3)})
        if branches and all(branch["status"] == "error" for branch in branches):
            raise RuntimeError("Every selected retrieval branch failed: " + "; ".join(str(b.get("error")) for b in branches))
        trace = [*state["trace"], {"stage": "search", "branches": [
            {"name": b["name"], "results": len(b["results"]), "status": b["status"]} for b in branches]}]
        return {"branches": branches, "trace": trace}

    def _fuse(self, state: RetrieveState) -> dict:
        """retrieve.fuse: RRF, min-max weighted, or legacy, with the branch weights of the recipe."""
        search, fusion = state["stages"]["search"], state["stages"]["fusion"]
        weights = {name: float(search[f"{name}_weight"]) for name in ("vector", "graph", "sql", "bm25")}
        fused = fuse(state["branches"], fusion["option"], state["query"], int(fusion.get("k", 60)), weights)
        candidates = self._retriever.attach_metadata(fused, candidate_pool(state["stages"]))
        return {"candidates": candidates, "scored_by": "fusion",
                "trace": [*state["trace"], {"stage": "fuse", "method": fusion["option"], "candidates": len(candidates)}]}

    def _graph_gate(self, state: RetrieveState) -> str:
        """retrieve.graph_gate: always, or auto and the query names a relationship."""
        option = state["stages"]["graph_expansion"]["option"]
        structural = any(word in state["query"].lower() for word in STRUCTURAL_WORDS)
        wanted = option == "always" or (option == "auto" and structural)
        return "expand" if wanted and "graph" in state["plan"].databases and state["candidates"] else "otherwise"

    def _expand(self, state: RetrieveState) -> dict:
        candidates = state["candidates"]
        expanded = self._store.graph_expand([str(item.get("unit_id")) for item in candidates[:4]], limit=state["plan"].top_k)
        known = {str(item.get("unit_id")) for item in candidates}
        added = [item for item in expanded if str(item.get("unit_id")) not in known]
        return {"candidates": [*candidates, *added], "trace": [*state["trace"], {"stage": "expand", "added": len(added)}]}

    def _chain(self, state: RetrieveState) -> str:
        """rank.chain: a reranker in the recipe chain has not run yet."""
        return "reranker left" if state["step"] < len(state["stages"]["rerankers"]) and len(state["candidates"]) > 1 else "otherwise"

    def _rerank(self, state: RetrieveState) -> dict:
        """rank.rerank: runs the next reranker. An error keeps the order from the step before."""
        entry = state["stages"]["rerankers"][state["step"]]
        pool_size = int(entry["candidate_pool"])
        pool, rest = state["candidates"][:pool_size], state["candidates"][pool_size:]
        option, error = entry["option"], ""
        try:
            if option == "llm":
                ranked = llm_score_rerank(self._connections, ModelRef(**entry["model"]), state["query"], pool,
                                          float(entry.get("temperature", 0.0)), entry.get("max_tokens"))
            elif option == "mmr":
                ranked = mmr_rerank(pool, len(pool), float(entry["lambda"]))
            elif option == "api":
                ranked = self._api.rerank(state["query"], pool)
            else:
                ranked = self._flashrank.rerank(state["query"], pool, entry["model_name"])
            scored_by = option
        except Exception as exc:  # noqa: BLE001 - the model says: keep the earlier order and record the fallback
            ranked, scored_by, error = pool, state["scored_by"], str(exc)[:300]
        trace = [*state["trace"], {"stage": "rerank", "reranker": option, "pool": len(pool), "error": error}]
        return {"candidates": [*ranked, *rest], "step": state["step"] + 1, "scored_by": scored_by, "trace": trace}

    def _cutoff(self, state: RetrieveState) -> dict:
        """rank.cutoff: drops candidates under a fraction of the top score of the last stage that scored."""
        candidates, stages = state["candidates"], state["stages"]
        minimum = float(stages["cutoff"]["min_score"])
        top_k = int(stages["context"]["top_k"])
        key = "score" if state["scored_by"] == "fusion" else "rerank_score"
        kept = candidates
        if minimum > 0 and candidates:
            top = max(float(item.get(key) or 0.0) for item in candidates)
            kept = [item for item in candidates if float(item.get(key) or 0.0) >= minimum * top] or candidates[:1]
        return {"candidates": kept[:top_k], "trace": [*state["trace"], {"stage": "cutoff", "kept": len(kept[:top_k]), "by": key}]}

    def _context(self, state: RetrieveState) -> dict:
        """retrieve.context: reads details through store references, then widens the context."""
        units = self._retriever.read_units(state["candidates"], state["plan"])
        trace = state["trace"]
        if state["stages"].get("detail_fallback"):  # Set by the app per turn. It is not a recipe stage.
            units, used = self._retriever.detail_fallback(state["query"], state["candidates"], units, state["plan"])
            if used:
                trace = [*trace, {"stage": "detailed_store_query", "results": len(units)}]
        sources = [{"unit_id": unit.unit_id, "asset_id": unit.asset_id, "asset_name": unit.asset_name, "title": unit.title,
                    "chunking_strategy": unit.chunking_strategy, "unit_type": unit.unit_type,
                    "text": unit.text, "score": unit.score} for unit in units]
        return {"sources": sources, "trace": trace}


def plan_for(stages: dict[str, Any]) -> RetrievalPlan:
    """The RetrievalPlan that the Nimbus store calls read: databases, scope, and context expansion."""
    search, context = stages["search"], stages["context"]
    return RetrievalPlan(
        top_k=int(context["top_k"]),
        databases=tuple(search["databases"]),
        search_scope=search["scope"],
        query_transform=stages["transform"]["option"],
        fusion=stages["fusion"]["option"],
        rrf_k=int(stages["fusion"].get("k", 60)),
        graph_expansion=stages["graph_expansion"]["option"],
        context_expansion=context["expansion"],
    )


def candidate_pool(stages: dict[str, Any]) -> int:
    pools = [int(entry["candidate_pool"]) for entry in stages["rerankers"]]
    return max([int(stages["context"]["top_k"]) * 2, 8, *pools])
