"""nimbus.eval.recipes.catalog: every stage, its options, the parameter limits, and which options use a model.

One catalog in code feeds recipe validation and the dashboard forms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DATABASES = ("vector", "graph", "sql")
NIMBUS_CHUNKERS = (
    "fixed_size", "sentence", "paragraph", "recursive", "semantic", "structure_aware",
    "sliding_window", "parent_child", "agentic", "query_aware", "no_chunking",
)
FLASHRANK_MODELS = ("ms-marco-TinyBERT-L-2-v2", "ms-marco-MiniLM-L-12-v2")
MAX_RERANKERS = 3


@dataclass(frozen=True)
class Param:
    """One recipe parameter. kind: int, float, bool, choice, set, or model (a model reference)."""

    name: str
    kind: str
    default: Any = None
    low: float | None = None
    high: float | None = None
    choices: tuple[str, ...] = ()
    required: bool = False

    def describe(self) -> dict:
        out: dict[str, Any] = {"name": self.name, "kind": self.kind, "default": self.default, "required": self.required}
        if self.low is not None:
            out["min"], out["max"] = self.low, self.high
        if self.choices:
            out["choices"] = list(self.choices)
        return out


@dataclass(frozen=True)
class Option:
    id: str
    label: str
    params: tuple[Param, ...] = ()

    @property
    def uses_model(self) -> bool:
        return any(param.kind == "model" for param in self.params)

    def describe(self) -> dict:
        return {"id": self.id, "label": self.label, "uses_model": self.uses_model, "params": [p.describe() for p in self.params]}


@dataclass(frozen=True)
class Stage:
    """A recipe stage. A stage with max_items > 1 is an ordered chain of options (the reranker chain)."""

    id: str
    label: str
    options: tuple[Option, ...]
    default: str | None = None
    max_items: int = 1
    notes: tuple[str, ...] = field(default_factory=tuple)

    def option(self, option_id: str) -> Option | None:
        return next((option for option in self.options if option.id == option_id), None)

    def describe(self) -> dict:
        out: dict[str, Any] = {"id": self.id, "label": self.label, "options": [o.describe() for o in self.options]}
        if self.max_items > 1:
            out["chain"], out["max_items"] = True, self.max_items
        else:
            out["default"] = self.default
        if self.notes:
            out["notes"] = list(self.notes)
        return out


def _model(name: str = "model") -> Param:
    return Param(name, "model", required=True)


def _pool() -> Param:
    return Param("candidate_pool", "int", 12, 2, 40)


def _size(default: int) -> Param:
    return Param("size_words", "int", default, 20, 2000)


def _overlap(default: int = 0) -> Param:
    return Param("overlap_words", "int", default, 0, 1000)


_CHUNKER_PARAMS: dict[str, tuple[Param, ...]] = {
    "fixed_size": (_size(260),),
    "sentence": (_size(220),),
    "paragraph": (_size(320),),
    "recursive": (_size(260),),
    "semantic": (_size(300), Param("similarity_threshold", "float", 0.62, 0.0, 1.0)),
    "structure_aware": (_size(360),),
    "sliding_window": (_size(260), _overlap(60)),
    "parent_child": (_size(260),),
    "agentic": (_model(), Param("max_chunks", "int", 24, 1, 200)),
    "query_aware": (_size(260),),
    "no_chunking": (),
}

INGESTION_STAGES: tuple[Stage, ...] = (
    Stage("extraction", "Extraction", (Option("standard", "Text, OCR, and transcripts", (Param("ocr", "bool", True),)),), "standard"),
    Stage("cleaning", "Cleaning", (
        Option("none", "None"),
        Option("normalize", "Normalize whitespace and Unicode"),
        Option("strip_repeated", "Remove repeated headers and footers"),
    ), "normalize"),
    Stage("chunking", "Chunking", tuple(
        Option(name, name.replace("_", " ").capitalize(), _CHUNKER_PARAMS[name]) for name in NIMBUS_CHUNKERS
    ) + (
        Option("markdown_header", "Markdown headers (LangChain)", (_size(400),)),
        Option("token", "Tokens (LangChain)", (Param("size_tokens", "int", 400, 32, 8000), Param("overlap_tokens", "int", 40, 0, 4000))),
    ), "structure_aware", notes=("Sizes are words, except the token splitter. Overlap must be smaller than the size.",)),
    Stage("summary", "Chunk summary", (
        Option("none", "None"),
        Option("first_words", "First words", (Param("words", "int", 48, 10, 200),)),
        Option("model", "Model summary", (_model(), Param("max_words", "int", 60, 20, 200))),
    ), "first_words"),
    Stage("keywords", "Keywords", (
        Option("none", "None"),
        Option("word_tokens", "Frequent words", (Param("count", "int", 8, 3, 20),)),
        Option("model", "Model keywords", (_model(), Param("count", "int", 8, 3, 20))),
    ), "word_tokens"),
    Stage("questions", "Hypothetical questions", (
        Option("none", "None"),
        Option("model", "Model questions", (_model(), Param("count", "int", 3, 1, 5))),
    ), "none", notes=("Each question gets its own vector that points to its chunk.",)),
    Stage("embedded_text", "Embedded text", (
        Option("chunk", "Chunk"),
        Option("header_and_chunk", "Header and chunk"),
        Option("summary", "Summary"),
        Option("questions", "Questions"),
    ), "header_and_chunk"),
    Stage("embedding", "Embedding model", (Option("model", "Embedding model", (_model(),)),), "model",
          notes=("A different embedding size needs empty indexes. Clear DBs gives them.",)),
    Stage("stores", "Detail stores", (Option("selected", "Selected stores", (Param("databases", "set", list(DATABASES), choices=DATABASES),)),), "selected"),
)

RETRIEVAL_STAGES: tuple[Stage, ...] = (
    Stage("policy", "Retrieval policy", (
        Option("model_decides", "Model decides"),
        Option("retrieve_first", "Retrieve first"),
    ), "retrieve_first", notes=('"Retrieve first" gives every answer model the same sources.',)),
    Stage("mode", "Agent mode", (
        Option("fast", "Fast: 1 retrieval call"),
        Option("balanced", "Balanced: 2 retrieval calls"),
        Option("deep", "Deep", (Param("max_agent_steps", "int", 6, 2, 12),)),
    ), "balanced"),
    Stage("transform", "Query transform", (
        Option("none", "None"),
        Option("rewrite", "Rewrite", (_model(),)),
        Option("multi_query", "Multi-query", (_model(), Param("count", "int", 3, 1, 5))),
        Option("hyde", "HyDE", (_model(),)),
    ), "none"),
    Stage("search", "Search branches", (Option("branches", "Branches", (
        Param("scope", "choice", "hybrid", choices=("metadata", "content", "hybrid")),
        Param("databases", "set", list(DATABASES), choices=DATABASES),
        Param("bm25", "bool", False),
        Param("vector_weight", "float", 1.0, 0.0, 5.0),
        Param("graph_weight", "float", 1.0, 0.0, 5.0),
        Param("sql_weight", "float", 1.0, 0.0, 5.0),
        Param("bm25_weight", "float", 1.0, 0.0, 5.0),
    )),), "branches", notes=("BM25 is a fused branch only.",)),
    Stage("fusion", "Fusion", (
        Option("rrf", "Reciprocal rank fusion", (Param("k", "int", 60, 1, 1000),)),
        Option("weighted", "Min-max weighted"),
        Option("legacy", "Legacy"),
    ), "rrf"),
    Stage("graph_expansion", "Graph expansion", (
        Option("off", "Off"), Option("auto", "Auto"), Option("always", "Always"),
    ), "auto"),
    Stage("rerankers", "Reranker chain", (
        Option("llm", "LLM scores", (_model(), _pool(), Param("temperature", "float", 0.0, 0.0, 2.0),
                                     Param("max_tokens", "int", 2000, 128, 8192))),
        Option("mmr", "MMR diversity", (Param("lambda", "float", 0.7, 0.0, 1.0), _pool())),
        Option("api", "Rerank API", (_pool(),)),
        Option("flashrank", "FlashRank cross-encoder", (Param("model_name", "choice", FLASHRANK_MODELS[0], choices=FLASHRANK_MODELS), _pool())),
    ), max_items=MAX_RERANKERS, notes=("Rerankers run in order. An empty chain keeps the fused order.",)),
    Stage("cutoff", "Cutoff", (Option("relative", "Relative to the top score", (Param("min_score", "float", 0.0, 0.0, 1.0),)),), "relative",
          notes=("0 turns the cutoff off. At least one candidate stays.",)),
    Stage("context", "Result and context", (Option("set", "Result", (
        Param("top_k", "int", 6, 1, 20),
        Param("expansion", "choice", "none", choices=("none", "neighbors", "parent")),
    )),), "set"),
    Stage("answer", "Answer model", (
        Option("none", "Retrieval only"),
        Option("model", "Answer model", (_model(), Param("temperature", "float", 0.0, 0.0, 2.0))),
    ), "none"),
    Stage("judge", "Judge model", (
        Option("none", "No judge"),
        Option("model", "Judge model", (_model(),)),
    ), "none"),
)

STAGES: dict[str, tuple[Stage, ...]] = {"ingestion": INGESTION_STAGES, "retrieval": RETRIEVAL_STAGES}


def describe_catalog(connections: list[dict]) -> dict:
    """The stage_catalog data item: both stage lists, the connections, and the model of every connection."""
    return {
        "ingestion_stages": [stage.describe() for stage in INGESTION_STAGES],
        "retrieval_stages": [stage.describe() for stage in RETRIEVAL_STAGES],
        "connections": connections,
        "models": [{"connection": item["name"], "model": model} for item in connections for model in item.get("models", [])],
    }
