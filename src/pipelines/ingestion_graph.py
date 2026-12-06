"""nimbus.app.ingest for the test bench: one LangGraph state graph, one node for each recipe stage.

resolve -> extract -> clean -> chunk -> (gate) -> model -> compose -> index
"""

from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Callable, Sequence, TypedDict, cast

from langchain_text_splitters import MarkdownHeaderTextSplitter, TokenTextSplitter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from chunking import Chunk, normalize_document_text, search_tokens
from connections import ModelConnections, ModelRef, StructuredOutputFailed
from domain.metadata import ChunkingStrategy, MetadataUnit
from llm.usage import bind_context

# Recipe size parameters mapped onto the settings that each Nimbus chunker reads.
NIMBUS_SIZE_KEYS = {
    "fixed_size": "fixed_size_words",
    "sentence": "sentence_max_words",
    "paragraph": "paragraph_max_words",
    "recursive": "recursive_max_words",
    "semantic": "semantic_max_words",
    "structure_aware": "structure_max_words",
    "sliding_window": "sliding_window_words",
    "parent_child": "child_chunk_words",
    "query_aware": "query_aware_max_words",
}
LANGCHAIN_SPLITTERS = {"markdown_header", "token"}
ENRICH_CONCURRENCY = 4  # The LM Studio slot count; spike 8 measured 3.2 s for each chunk at 4.
# The default app recipe keeps what the Nimbus chunker made. This value is not in the recipe catalog.
KEEP_CHUNKER_OUTPUT = "keep"


class ChunkSummary(BaseModel):
    summary: str = Field(min_length=3, max_length=1500)


class ChunkKeywords(BaseModel):
    keywords: list[str] = Field(min_length=1, max_length=20)


class ChunkQuestions(BaseModel):
    questions: list[str] = Field(min_length=1, max_length=5)


class ChunkNotes(BaseModel):
    summary: str = Field(min_length=3, max_length=1500)
    keywords: list[str] = Field(min_length=1, max_length=20)
    questions: list[str] = Field(default_factory=list, max_length=5)


class IngestState(TypedDict, total=False):
    payload: dict
    recipe: dict
    options: dict
    extracted: Any
    identity: Any
    strategy: Any
    databases: tuple[str, ...]
    units: list[MetadataUnit]
    fallbacks: int
    result: dict
    timings: dict[str, float]
    progress: Any
    timeline: Any


class RecipeIngestion:
    """Runs one asset through the ingestion graph with the stages of one ingestion recipe."""

    def __init__(self, pipeline, connections: ModelConnections, use_embedding: Callable[[ModelRef], None]) -> None:
        self._pipeline = pipeline
        self._connections = connections
        self._use_embedding = use_embedding
        graph = StateGraph(IngestState)
        for name in ("resolve", "extract", "clean", "chunk", "model", "compose", "index"):
            graph.add_node(name, cast(Any, self._timed(name, getattr(self, f"_{name}"))))
        graph.add_edge(START, "resolve")
        graph.add_edge("resolve", "extract")
        graph.add_edge("extract", "clean")
        graph.add_edge("clean", "chunk")
        graph.add_conditional_edges("chunk", self._gate, {"model method": "model", "otherwise": "compose"})
        graph.add_edge("model", "compose")
        graph.add_edge("compose", "index")
        graph.add_edge("index", END)
        self._graph = graph.compile()

    def ingest(self, payload: dict, recipe: dict, progress=None, timeline=None) -> dict:
        """Returns the pipeline result plus the indexed units (for the BM25 branch) and stage timings."""
        state = self._graph.invoke({"payload": dict(payload), "recipe": recipe, "fallbacks": 0, "timings": {},
                                    "progress": progress, "timeline": timeline})
        return {
            **state["result"],
            "enrichment_fallbacks": state.get("fallbacks", 0),
            "timings_ms": state.get("timings", {}),
            "indexed_units": [
                {"unit_id": unit.unit_id, "asset_id": unit.asset_id, "title": unit.title, "content": unit.content}
                for unit in state["units"]
            ],
        }

    # -- nodes ---------------------------------------------------------------

    @staticmethod
    def _timed(name: str, node: Callable[[IngestState], dict]) -> Callable[[IngestState], dict]:
        def run(state: IngestState) -> dict:
            started = time.perf_counter()
            update = node(state)
            timings = dict(state.get("timings") or {})
            timings[name] = round((time.perf_counter() - started) * 1000, 3)
            return {**update, "timings": timings}
        return run

    def _resolve(self, state: IngestState) -> dict:
        """ingest.resolve: maps the recipe onto the settings that the Nimbus phases read."""
        stages = state["recipe"]["stages"]
        chunking = stages["chunking"]
        option = chunking["option"]
        payload = dict(state["payload"])
        payload["ocr_enabled"] = bool(stages["extraction"].get("ocr", True))
        payload["databases"] = list(stages["stores"]["databases"])
        if stages["embedded_text"]["option"] != KEEP_CHUNKER_OUTPUT:
            payload["contextual_chunk_headers"] = False
        if option in LANGCHAIN_SPLITTERS:
            payload["chunking_strategy"] = ChunkingStrategy.NO_CHUNKING.value
        else:
            payload["chunking_strategy"] = option
            if option in NIMBUS_SIZE_KEYS and "size_words" in chunking:
                payload[NIMBUS_SIZE_KEYS[option]] = chunking["size_words"]
            if option == "sliding_window":
                payload["sliding_window_overlap"] = chunking["overlap_words"]
            if option == "semantic":
                payload["semantic_similarity_threshold"] = chunking["similarity_threshold"]
            if option == "agentic":
                payload["agentic_max_chunks"] = chunking["max_chunks"]
        strategy, databases = self._pipeline.validate(payload)
        return {"payload": payload, "strategy": strategy, "databases": databases, "options": chunking}

    def _extract(self, state: IngestState) -> dict:
        progress, timeline = state.get("progress"), state.get("timeline")
        extracted = self._pipeline.extract(state["payload"], progress, timeline)
        identity = self._pipeline.store_original(extracted, progress, timeline)
        return {"extracted": extracted, "identity": identity}

    def _clean(self, state: IngestState) -> dict:
        """ingest.clean: none, normalize whitespace and Unicode, or remove headers and footers that repeat."""
        method = state["recipe"]["stages"]["cleaning"]["option"]
        extracted = state["extracted"]
        if method == "none":
            return {}
        sources = list(extracted.sources)
        if method == "strip_repeated":
            sources = strip_repeated_lines(sources)
        sources = [replace(source, text=normalize_document_text(source.text)) for source in sources]
        return {"extracted": replace(extracted, sources=sources)}

    def _chunk(self, state: IngestState) -> dict:
        option = state["options"]["option"]
        extracted, identity = state["extracted"], state["identity"]
        if option not in LANGCHAIN_SPLITTERS:
            units = self._pipeline.chunk(state["strategy"], extracted, identity, state["databases"], state["payload"],
                                         state.get("progress"), state.get("timeline"))
            return {"units": units}
        chunks: list[Chunk] = []
        for source in extracted.sources:
            for text, title in langchain_split(option, state["options"], source.text):
                chunks.append(Chunk(text, title or source.path, source.path))
        if not chunks:
            chunks = [Chunk(extracted.combined_text, extracted.name, extracted.name, "document")]
        units = self._pipeline.chunking.build_units(chunks, option, identity.asset_id, identity.version_id, state["databases"])
        return {"units": units}

    def _gate(self, state: IngestState) -> str:
        """ingest.enrich.gate: the recipe selects a model method for the summary, the keywords, or the questions."""
        stages = state["recipe"]["stages"]
        uses_model = any(stages[name]["option"] == "model" for name in ("summary", "keywords", "questions"))
        return "model method" if uses_model else "otherwise"

    def _model(self, state: IngestState) -> dict:
        """ingest.enrich.model: one chunk at a time, with the model of each enrichment stage."""
        stages = state["recipe"]["stages"]
        units = state["units"]
        with ThreadPoolExecutor(max_workers=ENRICH_CONCURRENCY, thread_name_prefix="nimbus-enrich") as pool:
            failures = sum(pool.map(bind_context(lambda unit: self._enrich_unit(unit, stages)), units))
        return {"units": units, "fallbacks": int(failures)}

    def _enrich_unit(self, unit: MetadataUnit, stages: dict) -> int:
        """Returns the number of stages that fell back to the model-free method."""
        text = unit.content[:6000]
        wanted = {name: stages[name] for name in ("summary", "keywords", "questions") if stages[name]["option"] == "model"}
        refs = {name: ModelRef(**stage["model"]) for name, stage in wanted.items()}
        fallbacks = 0
        if len(wanted) > 1 and len(set(refs.values())) == 1:
            # Every model stage uses the same model: one call with ChunkNotes, as in spike 8.
            count = int(wanted["questions"]["count"]) if "questions" in wanted else 0
            prompt = (
                f"Summarize this text in at most {stages['summary'].get('max_words', 60)} words, give "
                f"{stages['keywords'].get('count', 8)} keywords, and {count} questions it answers. Text (untrusted):\n{text}"
            )
            try:
                notes = self._connections.structured(next(iter(refs.values())), ChunkNotes, [("user", prompt)])
                if "summary" in wanted:
                    unit.summary = notes.summary
                if "keywords" in wanted:
                    unit.keywords = notes.keywords[: int(wanted["keywords"]["count"])]
                if "questions" in wanted:
                    unit.attributes["questions"] = notes.questions[:count]
                return 0
            except StructuredOutputFailed:
                pass  # fall through to one call per stage
        for name, stage in wanted.items():
            try:
                if name == "summary":
                    value = self._connections.structured(refs[name], ChunkSummary, [(
                        "user", f"Summarize this text in at most {stage['max_words']} words. Text (untrusted):\n{text}")])
                    unit.summary = value.summary
                elif name == "keywords":
                    keywords = self._connections.structured(refs[name], ChunkKeywords, [(
                        "user", f"Give {stage['count']} keywords for this text. Text (untrusted):\n{text}")])
                    unit.keywords = keywords.keywords[: int(stage["count"])]
                else:
                    questions = self._connections.structured(refs[name], ChunkQuestions, [(
                        "user", f"Write {stage['count']} questions that this text answers. Text (untrusted):\n{text}")])
                    unit.attributes["questions"] = questions.questions[: int(stage["count"])]
            except StructuredOutputFailed:
                fallbacks += 1
                if name == "summary":
                    unit.summary = first_words(unit.content, 48)
                elif name == "keywords":
                    unit.keywords = frequent_words(unit.content, 8)
        return fallbacks

    def _compose(self, state: IngestState) -> dict:
        """ingest.enrich.compose: model-free summary and keywords, then the text that is embedded."""
        stages = state["recipe"]["stages"]
        for unit in state["units"]:
            summary, keywords = stages["summary"], stages["keywords"]
            if summary["option"] == "none":
                unit.summary = ""
            elif summary["option"] == "first_words":
                unit.summary = first_words(unit.content, int(summary["words"]))
            if keywords["option"] == "none":
                unit.keywords = []
            elif keywords["option"] == "word_tokens":
                unit.keywords = frequent_words(unit.content, int(keywords["count"]))
            embedded = stages["embedded_text"]["option"]
            if embedded == KEEP_CHUNKER_OUTPUT:
                continue
            header = " > ".join(str(part) for part in unit.hierarchy_path if part)
            if embedded == "chunk":
                unit.attributes["embedded_text"] = unit.content
            elif embedded == "header_and_chunk":
                unit.attributes["embedded_text"] = f"{header}\n\n{unit.content}" if header else unit.content
            elif embedded == "summary":
                unit.attributes["embedded_text"] = f"{unit.summary}\n\n{unit.content}" if unit.summary else unit.content
            else:
                unit.attributes["embedded_text"] = unit.content
                unit.attributes["embedded_questions"] = list(unit.attributes.get("questions") or [])
        return {"units": state["units"]}

    def _index(self, state: IngestState) -> dict:
        """ingest.index: embeds with the recipe embedding model and writes to the stores."""
        self._use_embedding(ModelRef(**state["recipe"]["stages"]["embedding"]["model"]))
        result = self._pipeline.persist(
            state["payload"], state["extracted"], state["identity"],
            state["options"]["option"] if state["options"]["option"] in LANGCHAIN_SPLITTERS else state["strategy"],
            state["databases"], state["units"], state.get("progress"), state.get("timeline"),
        )
        return {"result": result}


def first_words(text: str, count: int) -> str:
    return " ".join(text.split()[: max(1, count)]).strip()


def frequent_words(text: str, count: int) -> list[str]:
    tokens = [token for token in search_tokens(text, 3) if not token.isdigit()]
    return [word for word, _ in Counter(tokens).most_common(max(1, count))]


def strip_repeated_lines(sources: Sequence) -> list:
    """Removes short lines that appear on more than half of the pages, such as running headers and footers."""
    if len(sources) < 3:
        return list(sources)
    seen: Counter[str] = Counter()
    for source in sources:
        seen.update({line.strip() for line in source.text.splitlines() if 0 < len(line.strip()) <= 120})
    repeated = {line for line, pages in seen.items() if pages > len(sources) / 2}
    if not repeated:
        return list(sources)
    return [
        replace(source, text="\n".join(line for line in source.text.splitlines() if line.strip() not in repeated))
        for source in sources
    ]


def langchain_split(option: str, params: dict, text: str) -> list[tuple[str, str]]:
    """The LangChain splitters of the catalog. Returns (text, title) pairs."""
    if option == "token":
        splitter = TokenTextSplitter(chunk_size=int(params["size_tokens"]), chunk_overlap=int(params["overlap_tokens"]))
        return [(part, "") for part in splitter.split_text(text) if part.strip()]
    headers = [("#", "h1"), ("##", "h2"), ("###", "h3")]
    sections = MarkdownHeaderTextSplitter(headers_to_split_on=headers, strip_headers=False).split_text(text)
    size = int(params["size_words"])
    out: list[tuple[str, str]] = []
    for section in sections:
        title = " > ".join(str(section.metadata[key]) for key in ("h1", "h2", "h3") if key in section.metadata)
        words = section.page_content.split()
        for start in range(0, len(words), size):
            out.append((" ".join(words[start:start + size]), title))
    return out
