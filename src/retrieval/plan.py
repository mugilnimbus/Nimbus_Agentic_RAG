"""The retrieval plan: every comparable retrieval choice for one search."""

from __future__ import annotations

from dataclasses import dataclass, replace

SEARCH_SCOPES = ("metadata", "content", "hybrid")
QUERY_TRANSFORMS = ("none", "rewrite", "multi_query", "hyde")
FUSION_METHODS = ("rrf", "weighted", "legacy")
GRAPH_EXPANSION = ("off", "auto", "always")
RERANKERS = ("none", "llm", "mmr", "api")
CONTEXT_EXPANSION = ("none", "neighbors", "parent")
PLAN_CHOICES: dict[str, tuple[str, ...]] = {
    "search_scope": SEARCH_SCOPES,
    "query_transform": QUERY_TRANSFORMS,
    "fusion": FUSION_METHODS,
    "graph_expansion": GRAPH_EXPANSION,
    "reranker": RERANKERS,
    "context_expansion": CONTEXT_EXPANSION,
}


@dataclass(frozen=True, slots=True)
class RetrievalPlan:
    """One validated set of retrieval choices. Fast mode turns off model-backed stages."""

    top_k: int = 6
    databases: tuple[str, ...] = ("vector", "graph", "sql")
    search_scope: str = "hybrid"
    query_transform: str = "none"
    multi_query_count: int = 3
    fusion: str = "rrf"
    rrf_k: int = 60
    graph_expansion: str = "auto"
    reranker: str = "none"
    candidate_pool: int = 12
    reranker_model: str = ""
    reranker_max_tokens: int = 700
    reranker_temperature: float = 0.0
    mmr_lambda: float = 0.7
    context_expansion: str = "none"


def choice(name: str, value: object, default: str) -> str:
    """Validate one named choice. An unknown value is an error, not a silent default."""
    text = str(value if value not in (None, "") else default).strip().lower()
    allowed = PLAN_CHOICES[name]
    if text not in allowed:
        raise ValueError(f"{name} must be one of: {', '.join(allowed)}.")
    return text


def _bounded_int(value: object, default: int, low: int, high: int) -> int:
    try:
        number = int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        number = default
    return max(low, min(number, high))


def _bounded_float(value: object, default: float, low: float, high: float) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        number = default
    return max(low, min(number, high))


def legacy_graph_expansion(value: object) -> str:
    """Read graph expansion, accepting the older true/false form of the setting."""
    if isinstance(value, bool):
        return "auto" if value else "off"
    return choice("graph_expansion", value, "auto")


def retrieval_plan(
    settings: dict,
    mode: str = "balanced",
    *,
    databases: tuple[str, ...] | list[str] | None = None,
    overrides: dict | None = None,
) -> RetrievalPlan:
    """Build the effective plan from settings, the agent mode, and per-run overrides."""
    values = {**settings, **(overrides or {})}
    mode_name = str(mode or "balanced").strip().lower()
    reranker = choice("reranker", values.get("reranker"), "none")
    plan = RetrievalPlan(
        top_k=_bounded_int(values.get("top_k"), 6, 1, 20),
        databases=tuple(databases or values.get("databases") or ("vector", "graph", "sql")),
        search_scope=choice("search_scope", values.get("search_scope"), "hybrid"),
        query_transform=choice("query_transform", values.get("query_transform"), "none"),
        multi_query_count=_bounded_int(values.get("multi_query_count"), 3, 1, 5),
        fusion=choice("fusion", values.get("fusion"), "rrf"),
        rrf_k=_bounded_int(values.get("rrf_k"), 60, 1, 1000),
        graph_expansion=legacy_graph_expansion(values.get("graph_expansion", "auto")),
        reranker=reranker,
        candidate_pool=_bounded_int(values.get("reranker_candidate_pool"), 12, 2, 40),
        reranker_model=str(values.get("reranker_model") or "").strip(),
        reranker_max_tokens=_bounded_int(values.get("reranker_max_tokens"), 700, 128, 4096),
        reranker_temperature=_bounded_float(values.get("reranker_temperature"), 0.0, 0.0, 2.0),
        mmr_lambda=_bounded_float(values.get("mmr_lambda"), 0.7, 0.0, 1.0),
        context_expansion=choice("context_expansion", values.get("context_expansion"), "none"),
    )
    if mode_name == "fast":
        plan = replace(plan, query_transform="none", reranker="none", graph_expansion="off")
    return plan
