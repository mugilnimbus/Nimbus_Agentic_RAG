"""nimbus.app: the recipes of the default pipeline, built from the app settings.

Until the owner adopts a test bench pipeline, the app runs the same LangGraph graphs with these recipes.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from connections import DEFAULT_CONNECTION
from domain.metadata import ChunkingStrategy, StorageTarget
from pipelines.ingestion_graph import KEEP_CHUNKER_OUTPUT
from retrieval.plan import RetrievalPlan, retrieval_plan


def _model(model: str) -> dict[str, str]:
    return {"connection": DEFAULT_CONNECTION, "model": model}


def ingestion_recipe(payload: Mapping[str, Any], embedding_model: str) -> dict:
    """One upload keeps its own chunking and stores, and the summary and keywords that the chunker made."""
    option = ChunkingStrategy.parse(payload.get("chunking_strategy")).value
    chunking: dict[str, Any] = {"option": option}
    if option == "sliding_window":
        chunking["overlap_words"] = int(payload.get("sliding_window_overlap") or 0)
    elif option == "semantic":
        chunking["similarity_threshold"] = float(payload.get("semantic_similarity_threshold") or 0.62)
    elif option == "agentic":
        chunking["max_chunks"] = int(payload.get("agentic_max_chunks") or 24)
    keep = {"option": KEEP_CHUNKER_OUTPUT}
    return {"name": "App settings", "stages": {
        "extraction": {"option": "standard", "ocr": bool(payload.get("ocr_enabled", True))},
        "cleaning": {"option": "none"},
        "chunking": chunking,
        "summary": keep,
        "keywords": keep,
        "questions": {"option": "none"},
        "embedded_text": keep,
        "embedding": {"option": "model", "model": _model(embedding_model)},
        "stores": {"option": "selected", "databases": list(StorageTarget.parse_many(payload.get("databases")))},
    }}


def retrieval_recipe(
    settings: Mapping[str, Any],
    mode: str,
    chat_model: str,
    databases: Sequence[str] | None = None,
    *,
    top_k: int | None = None,
    temperature: float = 0.0,
) -> dict:
    """The retrieval settings as a recipe. Fast mode turns off the model stages, as the plan says."""
    overrides = {"top_k": top_k} if top_k is not None else None
    plan = retrieval_plan(dict(settings), mode, databases=tuple(databases) if databases else None, overrides=overrides)
    helper = plan.reranker_model or chat_model
    steps = int(settings.get("max_agent_steps", 6))
    return {"name": "App settings", "stages": {
        "policy": {"option": "model_decides"},
        "mode": {"option": "deep", "max_agent_steps": max(2, min(steps, 12))} if mode == "deep" else {"option": mode},
        "transform": _transform(plan, helper),
        "search": {"option": "branches", "scope": plan.search_scope, "databases": list(plan.databases), "bm25": False,
                   "vector_weight": 1.0, "graph_weight": 1.0, "sql_weight": 1.0, "bm25_weight": 1.0},
        "fusion": {"option": "rrf", "k": plan.rrf_k} if plan.fusion == "rrf" else {"option": plan.fusion},
        "graph_expansion": {"option": plan.graph_expansion},
        "rerankers": _rerankers(plan, helper),
        "cutoff": {"option": "relative", "min_score": 0.0},
        "context": {"option": "set", "top_k": plan.top_k, "expansion": plan.context_expansion},
        "answer": {"option": "model", "model": _model(chat_model), "temperature": temperature},
        "judge": {"option": "none"},
    }}


def _transform(plan: RetrievalPlan, model: str) -> dict:
    if plan.query_transform == "none":
        return {"option": "none"}
    stage: dict[str, Any] = {"option": plan.query_transform, "model": _model(model)}
    if plan.query_transform == "multi_query":
        stage["count"] = plan.multi_query_count
    return stage


def _rerankers(plan: RetrievalPlan, model: str) -> list[dict]:
    if plan.reranker == "llm":
        return [{"option": "llm", "model": _model(model), "candidate_pool": plan.candidate_pool,
                 "temperature": plan.reranker_temperature, "max_tokens": plan.reranker_max_tokens}]
    if plan.reranker == "mmr":
        return [{"option": "mmr", "lambda": plan.mmr_lambda, "candidate_pool": plan.candidate_pool}]
    if plan.reranker == "api":
        return [{"option": "api", "candidate_pool": plan.candidate_pool}]
    return []
