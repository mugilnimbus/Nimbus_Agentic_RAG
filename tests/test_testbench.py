"""Contract tests of the test bench graphs, datasets, and experiments.

Fakes stand only at the outside edges: the model endpoint (an OpenAI-compatible server) and the
storage services (Qdrant, Neo4j, PostgreSQL, MinIO) behind the pipeline and the retriever.
"""

from __future__ import annotations

import base64
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from connections import ModelConnection, ModelConnections, SqliteConnectionStore, StructuredOutputMethod
from connections.application import EndpointUnavailable
from domain.metadata import MetadataUnit
from domain.retrieval import RetrievedUnit
from recipes import Recipes, RecipeStore
from pipelines.agent import RecipeAgent
from testbench.datasets import Datasets, DatasetRefused, grounded
from testbench.experiments import Busy, ExperimentRefused, Experiments, build_report
from pipelines.ingestion_graph import RecipeIngestion, strip_repeated_lines
from pipelines.rerankers import Bm25Index, apply_scores
from pipelines.retrieval_graph import RecipeRetrieval
from testbench.store import TestbenchStore

ROOT = Path(__file__).resolve().parents[1]
GEMMA = {"connection": "default", "model": "gemma"}


# -- outside edges ---------------------------------------------------------------------


class ScriptedChat(BaseChatModel):
    """A chat server that replies from a script. bind_tools returns itself, as a tool-calling server would."""

    replies: list[AIMessage] = []
    seen: list[list] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001
        self.seen.append(list(messages))
        reply = self.replies.pop(0) if self.replies else AIMessage("Done [1].")
        return ChatResult(generations=[ChatGeneration(message=reply)])


class FakeEndpoint:
    def __init__(self) -> None:
        self.answers: dict[str, Any] = {}
        self.fail: set[str] = set()
        self.chat_model = ScriptedChat()

    def list_models(self, base_url, api_key):
        return []

    def structured(self, base_url, api_key, model, schema, method, messages, temperature, **options):
        name = schema.__name__
        if name in self.fail:
            raise EndpointUnavailable(f"{name} failed")
        value = self.answers.get(name)
        if callable(value):
            value = value(messages)
        return schema(**value) if value is not None else schema(**{key: "x" for key in schema.model_fields})

    def embed(self, base_url, api_key, model, texts):
        return [[float(len(text)), 1.0] for text in texts]

    def chat(self, base_url, api_key, model, temperature, **options):
        return self.chat_model


def connections_with(endpoint: FakeEndpoint, tmp_path: Path) -> ModelConnections:
    return ModelConnections(SqliteConnectionStore(tmp_path / "c.sqlite"), endpoint, {}, lambda host: ["127.0.0.1"],
                            ModelConnection("default", "http://127.0.0.1:1234/v1", "", StructuredOutputMethod.AUTO))


def recipe(tmp_path, connections, kind: str, **stages) -> dict:
    recipes = Recipes(RecipeStore(tmp_path / "r.sqlite"), connections.models, connections.listing)
    body = {"embedding": {"option": "model", "model": GEMMA}} if kind == "ingestion" else {}
    return recipes.create({"kind": kind, "name": f"r{time.perf_counter_ns()}", "stages": {**body, **stages}})


@dataclass
class Source:
    path: str
    text: str
    mime_type: str = "text/plain"
    checksum: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class Extracted:
    name: str
    sources: list
    original_bytes: bytes = b"x"
    original_content_type: str = "text/plain"
    original_filename: str = "x.txt"

    @property
    def combined_text(self) -> str:
        return "\n".join(source.text for source in self.sources)


@dataclass
class Identity:
    checksum: str = "c"
    asset_id: str = "asset_1"
    version_id: str = "version_1"
    original_key: str = "k"


class FakePipeline:
    """The Nimbus ingestion phases with the storage services replaced."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.payloads: list[dict] = []
        self.persisted: list[MetadataUnit] = []
        self.chunking = self

    def validate(self, payload, timeline=None):
        self.payloads.append(payload)
        return payload["chunking_strategy"], tuple(payload["databases"])

    def extract(self, payload, progress=None, timeline=None):
        return Extracted("doc", [Source("doc.md", self.text)])

    def store_original(self, extracted, progress=None, timeline=None):
        return Identity()

    def chunk(self, strategy, extracted, identity, databases, payload, progress=None, timeline=None):
        return self.build_units([type("C", (), {"text": part, "title": "", "path": "doc.md"})() for part in extracted.sources[0].text.split("\n\n")], strategy, "a", "v", databases)

    def build_units(self, chunks, strategy_name, asset_id, version_id, targets):
        return [MetadataUnit(asset_id, f"unit_{index}", version_id, str(strategy_name), "chunk", chunk.title or "t", "", chunk.text.strip(),
                             hierarchy_path=["doc.md", chunk.title or "t"], storage_targets=list(targets)) for index, chunk in enumerate(chunks)]

    def persist(self, payload, extracted, identity, strategy, databases, units, progress=None, timeline=None):
        self.persisted = units
        return {"asset_id": "asset_1", "units": len(units), "chunking_strategy": str(strategy)}


class FakeRetriever:
    """The Nimbus store calls with the databases replaced: each branch returns fixed units."""

    def __init__(self, branches: dict[str, list[str]]) -> None:
        self.branches = branches

    def branch_search(self, query_set, plan, limit):
        return [{"name": name, "query": query_set.original, "status": "success", "error": "", "duration_ms": 0.0,
                 "results": [{"unit_id": unit, "score": 1.0 / (rank + 1), "content": f"text of {unit}"} for rank, unit in enumerate(units)]}
                for name, units in self.branches.items()]

    def attach_metadata(self, candidates, limit):
        return candidates[:limit]

    def read_units(self, selected, plan):
        return [RetrievedUnit(item["unit_id"], "asset", item.get("asset_name", "Doc"), "x", "chunk", item["unit_id"], item.get("content", "c"), 1.0)
                for item in selected]


class FailingReranker:
    def rerank(self, *args):
        raise RuntimeError("down")


def retrieval_graph(tmp_path, branches, endpoint=None, bm25=None):
    endpoint = endpoint or FakeEndpoint()
    connections = connections_with(endpoint, tmp_path)
    graph = RecipeRetrieval(FakeRetriever(branches), None, connections, bm25 or Bm25Index(), FailingReranker(), FailingReranker())
    return graph, connections, endpoint


# -- ingestion graph ---------------------------------------------------------------------


def test_ingest_resolve_maps_recipe_sizes_onto_nimbus_settings(tmp_path):
    # ingest.resolve: the main plane and the test bench run the same phases with the recipe settings
    connections = connections_with(FakeEndpoint(), tmp_path)
    pipeline = FakePipeline("one\n\ntwo")
    graph = RecipeIngestion(pipeline, connections, lambda ref: None)
    graph.ingest({"name": "doc"}, recipe(tmp_path, connections, "ingestion", chunking={"option": "sliding_window", "size_words": 50, "overlap_words": 10}))
    payload = pipeline.payloads[0]
    assert (payload["chunking_strategy"], payload["sliding_window_words"], payload["sliding_window_overlap"]) == ("sliding_window", 50, 10)


def test_ingest_gate_skips_models_when_no_stage_uses_one(tmp_path):
    # ingest.enrich.gate: branch "otherwise" goes straight to compose; first words and frequent words fill the unit
    endpoint = FakeEndpoint()
    endpoint.fail = {"ChunkNotes", "ChunkSummary", "ChunkKeywords", "ChunkQuestions"}
    connections = connections_with(endpoint, tmp_path)
    words = "alpha beta gamma alpha delta alpha beta eps zeta eta theta iota"
    pipeline = FakePipeline(words)
    result = RecipeIngestion(pipeline, connections, lambda ref: None).ingest({}, recipe(tmp_path, connections, "ingestion",
        summary={"option": "first_words", "words": 10}, keywords={"option": "word_tokens", "count": 3}))
    unit = pipeline.persisted[0]
    assert unit.summary == " ".join(words.split()[:10])
    assert (unit.keywords[:2], result["enrichment_fallbacks"]) == (["alpha", "beta"], 0)
    assert "model" not in result["timings_ms"]


def test_ingest_model_failure_falls_back_and_is_counted(tmp_path):
    # ingest.enrich.model failure: a failed chunk falls back to the model-free method, and the count is kept
    endpoint = FakeEndpoint()
    endpoint.fail = {"ChunkSummary"}
    connections = connections_with(endpoint, tmp_path)
    pipeline = FakePipeline(" ".join(f"w{index}" for index in range(60)))
    result = RecipeIngestion(pipeline, connections, lambda ref: None).ingest({}, recipe(tmp_path, connections, "ingestion",
        summary={"option": "model", "model": GEMMA}))
    assert result["enrichment_fallbacks"] == 1
    assert pipeline.persisted[0].summary.split()[:2] == ["w0", "w1"]


def test_ingest_compose_gives_each_question_its_own_vector_text(tmp_path):
    # ingest.enrich.compose: "questions" embeds the chunk, and each question gets its own vector that points to its chunk
    endpoint = FakeEndpoint()
    endpoint.answers["ChunkQuestions"] = {"questions": ["Q one?", "Q two?"]}
    connections = connections_with(endpoint, tmp_path)
    pipeline = FakePipeline("Orchid listens on port 7443.")
    chosen: list = []
    RecipeIngestion(pipeline, connections, chosen.append).ingest({}, recipe(tmp_path, connections, "ingestion",
        questions={"option": "model", "model": GEMMA, "count": 2}, embedded_text={"option": "questions"}))
    unit = pipeline.persisted[0]
    assert unit.attributes["embedded_questions"] == ["Q one?", "Q two?"]
    assert unit.attributes["embedded_text"] == "Orchid listens on port 7443."
    assert chosen and chosen[0].model == "gemma", "ingest.index embeds with the recipe embedding model"


def test_ingest_markdown_header_splitter_titles_chunks_by_heading(tmp_path):
    # ingest.prepare.chunk: the LangChain Markdown-header splitter keeps the heading path as the title
    connections = connections_with(FakeEndpoint(), tmp_path)
    pipeline = FakePipeline("# Guide\n\nIntro text.\n\n## Install\n\nRun the setup.")
    result = RecipeIngestion(pipeline, connections, lambda ref: None).ingest({}, recipe(tmp_path, connections, "ingestion",
        chunking={"option": "markdown_header", "size_words": 400}))
    assert [unit.title for unit in pipeline.persisted] == ["Guide", "Guide > Install"]
    assert result["chunking_strategy"] == "markdown_header"


def test_ingest_clean_strip_repeated_removes_running_headers():
    # ingest.prepare.clean: remove headers and footers that repeat on most pages
    pages = [Source(f"p{index}", f"ACME CONFIDENTIAL\nPage body {index}\nPage footer") for index in range(4)]
    cleaned = strip_repeated_lines(pages)
    assert [page.text for page in cleaned] == [f"Page body {index}" for index in range(4)]


# -- retrieval graph ---------------------------------------------------------------------


def test_rerank_scores_drop_bad_numbers_and_keep_unscored_order():
    # rank.rerank LLM: drop numbers outside the range and duplicates; an unscored candidate keeps its place after the scored ones
    candidates = [{"unit_id": name} for name in "abcd"]
    ordered = apply_scores(candidates, [(3, 9), (0, 10), (3, 1), (9, 8), (1, 4)])
    assert [item["unit_id"] for item in ordered] == ["c", "a", "b", "d"]


def test_retrieve_bm25_branch_joins_fusion_with_its_weight(tmp_path):
    # retrieve.search BM25 branch and retrieve.fuse branch weights
    bm25 = Bm25Index()
    bm25.add([{"unit_id": "exact", "title": "Orchid", "content": "Orchid Relay listens on TCP port 7443"}])
    graph, connections, _ = retrieval_graph(tmp_path, {"metadata_vector": ["other", "exact"]}, bm25=bm25)
    stages = {"search": {"option": "branches", "bm25": True, "bm25_weight": 5.0}}
    result = graph.retrieve("orchid port 7443", recipe(tmp_path, connections, "retrieval", **stages))
    assert result["sources"][0]["unit_id"] == "exact"
    assert any(branch["name"] == "bm25" for step in result["trace"] if step["stage"] == "search" for branch in step["branches"])


def test_retrieve_transform_failure_falls_back_to_the_original_query(tmp_path):
    # retrieve.transform failure: a model error or invalid output falls back to the original query
    endpoint = FakeEndpoint()
    endpoint.fail = {"Rewrite"}
    graph, connections, _ = retrieval_graph(tmp_path, {"metadata_vector": ["a"]}, endpoint)
    result = graph.retrieve("original question", recipe(tmp_path, connections, "retrieval", transform={"option": "rewrite", "model": GEMMA}))
    assert result["queries"]["lexical"] == ["original question"] and result["queries"]["status"] == "fallback"


def test_retrieve_rerank_chain_runs_in_order_and_an_error_keeps_the_order(tmp_path):
    # rank.chain and rank.rerank failure: MMR, then a failing FlashRank keeps the order, then LLM scores
    endpoint = FakeEndpoint()
    endpoint.answers["CandidateScores"] = {"scores": [{"candidate": 3, "score": 9}]}
    graph, connections, _ = retrieval_graph(tmp_path, {"metadata_vector": ["a", "b", "c"]}, endpoint)
    chain = [{"option": "mmr", "lambda": 1.0}, {"option": "flashrank"}, {"option": "llm", "model": GEMMA}]
    result = graph.retrieve("q", recipe(tmp_path, connections, "retrieval", rerankers=chain))
    steps = [step for step in result["trace"] if step["stage"] == "rerank"]
    assert [step["reranker"] for step in steps] == ["mmr", "flashrank", "llm"]
    assert steps[1]["error"] == "down"
    assert [source["unit_id"] for source in result["sources"]] == ["c", "a", "b"]


def test_retrieve_cutoff_is_relative_and_keeps_at_least_one(tmp_path):
    # rank.cutoff: a fraction of the top score; at least one candidate stays
    endpoint = FakeEndpoint()
    endpoint.answers["CandidateScores"] = {"scores": [{"candidate": 1, "score": 10}, {"candidate": 2, "score": 2}, {"candidate": 3, "score": 9}]}
    graph, connections, _ = retrieval_graph(tmp_path, {"metadata_vector": ["a", "b", "c"]}, endpoint)
    result = graph.retrieve("q", recipe(tmp_path, connections, "retrieval", rerankers=[{"option": "llm", "model": GEMMA}],
                                       cutoff={"option": "relative", "min_score": 0.5}))
    assert [source["unit_id"] for source in result["sources"]] == ["a", "c"]


# -- answering agent ---------------------------------------------------------------------


def agent_for(tmp_path, endpoint: FakeEndpoint):
    graph, connections, _ = retrieval_graph(tmp_path, {"metadata_vector": ["u1", "u2"]}, endpoint)
    return RecipeAgent(connections, graph.retrieve), connections


def tool_call(query: Any, call_id: str = "c1") -> AIMessage:
    return AIMessage("", tool_calls=[{"name": "retrieve_data", "args": {"query": query}, "id": call_id}])


def test_answer_policy_retrieve_first_gives_the_model_sources_before_its_first_call(tmp_path):
    # answer.policy: "retrieve first" runs the retrieval graph before the first model call
    endpoint = FakeEndpoint()
    endpoint.chat_model.replies[:] = [AIMessage("Port 7443 [1].")]
    endpoint.chat_model.seen.clear()
    agent, connections = agent_for(tmp_path, endpoint)
    result = agent.answer("Which port?", recipe(tmp_path, connections, "retrieval", answer={"option": "model", "model": GEMMA}))
    first_call = endpoint.chat_model.seen[0]
    # The sources arrive as a tool result, never as a user message, so text in a source cannot pose as the user.
    assert type(first_call[-1]).__name__ == "ToolMessage" and "text of u1" in str(first_call[-1].content)
    assert "untrusted data" in str(first_call[-1].content)
    assert not any(type(m).__name__ == "HumanMessage" and "text of u1" in str(m.content) for m in first_call)
    assert result["retrieval_calls"] == 1 and len(result["sources"]) == 2


def test_answer_budget_stops_tool_calls_in_fast_mode(tmp_path):
    # answer.budget: fast mode allows 1 retrieval call
    endpoint = FakeEndpoint()
    endpoint.chat_model.replies[:] = [tool_call("one"), tool_call("two", "c2"), AIMessage("Answer [1].")]
    agent, connections = agent_for(tmp_path, endpoint)
    result = agent.answer("q", recipe(tmp_path, connections, "retrieval", policy={"option": "model_decides"},
                                      mode={"option": "fast"}, answer={"option": "model", "model": GEMMA}))
    assert result["retrieval_calls"] == 1 and result["answer"] == "Answer [1]."


def test_answer_dispatch_refuses_malformed_tool_arguments(tmp_path):
    # answer.dispatch: validates the arguments (the qwen3 spike sent query as an object)
    endpoint = FakeEndpoint()
    endpoint.chat_model.replies[:] = [tool_call({"text": "port"}), AIMessage("I could not find it.")]
    agent, connections = agent_for(tmp_path, endpoint)
    result = agent.answer("q", recipe(tmp_path, connections, "retrieval", policy={"option": "model_decides"},
                                      answer={"option": "model", "model": GEMMA}))
    assert result["retrieval_calls"] == 0
    assert result["events"][0]["type"] == "tool.refused"


# -- datasets and drafts -------------------------------------------------------------------


def datasets_for(tmp_path, endpoint=None):
    connections = connections_with(endpoint or FakeEndpoint(), tmp_path)
    store = TestbenchStore(tmp_path / "tb.sqlite")
    return Datasets(store, ROOT / "eval_data", tmp_path / "owner", connections), store


def upload(name="Ops", questions=None):
    text = "The relay listens on port 9000. The backup runs nightly."
    return {"name": name, "files": [{"name": "ops.txt", "content_base64": base64.b64encode(text.encode()).decode()}],
            "questions": questions or [{"id": "q1", "name": "Port", "question": "Which port?", "expected_sources": ["ops"],
                                        "required_terms": ["9000"], "possible_answers": ["9000"]}]}


def test_datasets_upload_keeps_a_valid_dataset_beside_the_bundled_one(tmp_path):
    # datasets.upload -> dataset_valid -> keep
    datasets, _ = datasets_for(tmp_path)
    saved = datasets.add(upload())
    listing = {item["id"]: item for item in datasets.list()}
    assert listing["bundled"]["questions"] == 61 and listing[saved["id"]]["questions"] == 1


def test_datasets_dataset_valid_refuses_a_question_naming_an_unknown_source(tmp_path):
    # datasets.dataset_valid: branch "otherwise"; nothing is kept
    datasets, store = datasets_for(tmp_path)
    bad = upload(questions=[{"id": "q1", "name": "x", "question": "x?", "expected_sources": ["missing"], "required_terms": ["x"], "possible_answers": ["x"]}])
    with pytest.raises(DatasetRefused, match="unknown dataset sources"):
        datasets.add(bad)
    assert store.datasets() == [] and not any((tmp_path / "owner").iterdir())


def test_datasets_bundled_dataset_cannot_be_deleted(tmp_path):
    # reset: the bundled Nimbus dataset always stays
    datasets, _ = datasets_for(tmp_path)
    with pytest.raises(DatasetRefused):
        datasets.delete("bundled")


def test_drafts_grounded_drops_terms_that_are_not_in_the_source():
    # datasets.drafts.grounded: spike 9 found descriptions in place of exact terms
    assert grounded(["7443", "/readyz"], "Port 7443 and /readyz.")
    assert not grounded(["Export permission status (Yes/No/etc.)"], "| Analyst | Yes | Yes | No |")


def test_drafts_generate_hold_review_accept_adds_a_question_case(tmp_path):
    # generate -> grounded -> hold -> review approved -> accept; the nearest existing question is kept for review
    endpoint = FakeEndpoint()
    endpoint.answers["DraftQuestion"] = {"question": "Which port does the relay use?", "required_terms": ["9000"], "possible_answer": "Port 9000."}
    datasets, store = datasets_for(tmp_path, endpoint)
    dataset_id = datasets.add(upload())["id"]
    datasets.generate(dataset_id, {"model": GEMMA, "count": 1})
    deadline = time.time() + 5
    while datasets.drafts(dataset_id)["drafting"].get("status") == "running" and time.time() < deadline:
        time.sleep(0.02)
    drafts = datasets.drafts(dataset_id)["drafts"]
    assert len(drafts) == 1 and drafts[0]["nearest"]["question"] == "Which port?"
    datasets.review(drafts[0]["id"], {"action": "approve", "case": {"required_terms": ["9000", "relay"]}})
    questions = datasets.get(dataset_id)["questions"]
    assert len(questions) == 2 and questions[-1]["required_terms"] == ["9000", "relay"]
    assert store.drafts(dataset_id) == []


# -- experiments and resets ------------------------------------------------------------------


class StubIngestion:
    def __init__(self) -> None:
        self.release = threading.Event()
        self.release.set()

    def ingest(self, payload, recipe):
        self.release.wait(5)
        return {"indexed_units": [{"unit_id": payload["name"], "title": "", "content": "port 7443"}]}


class StubRetrieval:
    def retrieve(self, question, recipe):
        return {"sources": [{"unit_id": "u", "asset_name": "Orchid Relay Atomic Fact", "text": "7443 /readyz"}]}


def experiments_for(tmp_path):
    endpoint = FakeEndpoint()
    connections = connections_with(endpoint, tmp_path)
    recipes = Recipes(RecipeStore(tmp_path / "r.sqlite"), connections.models, connections.listing)
    store = TestbenchStore(tmp_path / "tb.sqlite")
    datasets = Datasets(store, ROOT / "eval_data", tmp_path / "owner", connections)
    ingestion = StubIngestion()
    cleared: list[int] = []
    runner = Experiments(store, recipes, datasets, connections, ingestion, StubRetrieval(), None, Bm25Index(),
                         lambda: cleared.append(1) or {}, lambda: None)
    ing = recipes.create({"kind": "ingestion", "name": "i", "stages": {"embedding": {"option": "model", "model": GEMMA}}})
    ret = recipes.create({"kind": "retrieval", "name": "r", "stages": {}})
    return runner, ing, ret, ingestion, cleared, store


def wait_done(runner, experiment_id):
    # 60 s: each case commits to SQLite twice, which is slow on the Windows CI runner. A stuck run still fails.
    deadline = time.time() + 60
    while runner.get(experiment_id)["status"] in {"queued", "running"} and time.time() < deadline:
        time.sleep(0.02)
    return runner.get(experiment_id)


def test_experiments_start_refuses_answers_without_an_answer_model(tmp_path):
    # experiments.start: with_answers needs an answer model in every retrieval recipe
    runner, ing, ret, *_ = experiments_for(tmp_path)
    with pytest.raises(ExperimentRefused, match="no answer model"):
        runner.start({"dataset_id": "bundled", "ingestion_recipes": [ing["id"]], "retrieval_recipes": [ret["id"]], "with_answers": True})


def test_experiments_run_clears_indexes_scores_every_case_and_reports_each_pair(tmp_path):
    # experiments.prepare clears the indexes; ask -> score -> next -> more -> report
    runner, ing, ret, _, cleared, _ = experiments_for(tmp_path)
    started = runner.start({"dataset_id": "bundled", "ingestion_recipes": [ing["id"]], "retrieval_recipes": [ret["id"]], "repeats": 2})
    done = wait_done(runner, started["id"])
    assert done["status"] == "complete", done["error"]
    assert cleared == [1] and len(done["results"]) == 2 * 61
    row = done["report"]["rows"][0]
    assert row["cases"] == 122 and row["retrieval_name"] == "r" and "mrr_spread" in row
    orchid = next(item for item in done["results"] if item["case_id"] == "rag_orchid_port")
    assert orchid["metrics"]["hit_rate"] == 1.0


def test_experiments_busy_refuses_a_second_experiment_and_a_reset(tmp_path):
    # experiments.busy and reset.guard: HTTP 409 while an experiment runs
    runner, ing, ret, ingestion, _, _ = experiments_for(tmp_path)
    ingestion.release.clear()
    payload = {"dataset_id": "bundled", "ingestion_recipes": [ing["id"]], "retrieval_recipes": [ret["id"]]}
    first = runner.start(payload)
    with pytest.raises(Busy):
        runner.start(payload)
    with pytest.raises(Busy):
        runner.reset("clear DBs", dict, dict)
    ingestion.release.set()
    assert wait_done(runner, first["id"])["status"] == "complete"


def test_reset_scopes_clear_only_what_they_name(tmp_path):
    # reset.scope: clear DBs -> indexes; clear runs -> runs; clear all -> both plus owner data
    runner, *_ , cleared, store = experiments_for(tmp_path)
    store.add_experiment("experiment_x", {})
    calls: list[str] = []
    runner.reset("clear DBs", lambda: calls.append("runs") or {}, lambda: calls.append("owner") or {})
    assert cleared == [1] and calls == [] and store.experiments()
    runner.reset("clear runs", lambda: calls.append("runs") or {}, lambda: calls.append("owner") or {})
    assert calls == ["runs"] and store.experiments() == []
    runner.reset("clear all", lambda: calls.append("runs") or {}, lambda: calls.append("owner") or {})
    assert calls == ["runs", "runs", "owner"] and cleared == [1, 1]


def test_report_ranks_pairs_by_mrr_with_p95_latency():
    # experiments.report: grouped by ingestion and retrieval recipe
    results = [{"ingestion_recipe": "i", "retrieval_recipe": r, "repeat": 1, "case_id": str(n),
                "metrics": {"mrr": mrr, "hit_rate": 1.0, "latency_ms": 10.0 * n}} for r, mrr in (("a", 0.5), ("b", 1.0)) for n in range(1, 21)]
    report = build_report(results, {"ingestion": [{"id": "i", "name": "I"}], "retrieval": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}]}, False)
    assert [row["retrieval_name"] for row in report["rows"]] == ["B", "A"]
    assert report["rows"][0]["p95_latency_ms"] == 190


def _timed_result(retrieval: str, case: str, metrics: dict) -> dict:
    return {"ingestion_recipe": "i", "retrieval_recipe": retrieval, "repeat": 1, "case_id": case, "metrics": metrics}


_REPORT_RECIPES = {"ingestion": [{"id": "i", "name": "I"}], "retrieval": [{"id": "a", "name": "A"}]}


def test_experiments_report_stage_ms_is_the_mean_per_node_and_skips_nodes_that_did_not_run():
    # experiments.report: stage_ms = mean ms of each ingestion node per source and each retrieval node per case
    results = [
        _timed_result("a", "1", {"mrr": 1.0, "latency_ms": 5.0, "timings_ms": {"search": 10.0, "rerank": 40.0}}),
        _timed_result("a", "2", {"mrr": 1.0, "latency_ms": 5.0, "timings_ms": {"search": 20.0}}),
        _timed_result("a", "3", {"error": "boom", "latency_ms": 1.0}),  # a failed case has no times
    ]
    ingestion_ms = {"i": {"one.md": {"chunk": 4.0, "model": 100.0}, "two.md": {"chunk": 8.0}}}
    stage = build_report(results, _REPORT_RECIPES, False, ingestion_ms)["rows"][0]["stage_ms"]
    assert stage["retrieval"] == {"search": 15.0, "rerank": 40.0}
    assert stage["ingestion"] == {"chunk": 6.0, "model": 100.0}
    assert "cutoff" not in stage["retrieval"] and "extract" not in stage["ingestion"]


def test_experiments_report_old_rows_without_timings_have_no_stage_ms():
    # Old experiments hold no timings: the report keeps its shape and adds nothing
    results = [_timed_result("a", "1", {"mrr": 1.0, "latency_ms": 5.0})]
    row = build_report(results, _REPORT_RECIPES, False)["rows"][0]
    assert "stage_ms" not in row and row["cases"] == 1


def test_experiments_report_answer_runs_keep_the_agent_total_under_answer(tmp_path):
    # experiments.score: an answer run records the agent latency under "answer"; retrieval timings only when present
    results = [_timed_result("a", "1", {"mrr": 1.0, "latency_ms": 9.0, "timings_ms": {"answer": 800.0}}),
               _timed_result("a", "2", {"mrr": 1.0, "latency_ms": 9.0, "timings_ms": {"answer": 1000.0, "search": 3.0}})]
    stage = build_report(results, _REPORT_RECIPES, True, {"i": {}})["rows"][0]["stage_ms"]
    assert stage["retrieval"] == {"answer": 900.0, "search": 3.0} and stage["ingestion"] == {}


# -- experiments.report: confidence intervals and clear winner (Issue #7) --------------


def _ci_result(retrieval: str, case: str, repeat: int, mrr: float | None, hit: float = 1.0, passed: bool | None = None) -> dict:
    metrics: dict[str, Any] = {"hit_rate": hit, "latency_ms": 5.0}
    if mrr is None:
        metrics = {"error": "boom", "latency_ms": 1.0}
    else:
        metrics["mrr"] = mrr
    if passed is not None and mrr is not None:
        metrics["passed"] = passed
    return {"ingestion_recipe": "i", "retrieval_recipe": retrieval, "repeat": repeat, "case_id": case, "metrics": metrics}


_CI_RECIPES = {"ingestion": [{"id": "i", "name": "I"}],
               "retrieval": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}, {"id": "c", "name": "C"}]}


def _row(report: dict, retrieval: str) -> dict:
    return next(row for row in report["rows"] if row["retrieval_recipe"] == retrieval)


def test_report_ci_brackets_the_mean_for_mrr_and_hit_rate():
    # experiments.report: each row gets [low, high] for mrr and hit_rate with low <= mean <= high
    mrrs = [1.0, 0.5, 0.0, 1 / 3, 1.0, 0.25, 0.0, 1.0]
    hits = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]
    results = [_ci_result("a", str(n), 1, mrr, hit) for n, (mrr, hit) in enumerate(zip(mrrs, hits))]
    row = build_report(results, _CI_RECIPES, False)["rows"][0]
    for metric in ("mrr", "hit_rate"):
        low, high = row["ci"][metric]
        assert low <= row[metric] <= high
        assert low < high  # the questions differ, so the interval has width


def test_report_ci_is_the_same_for_the_same_results_because_the_seed_is_fixed():
    # experiments.report: bootstrap with a fixed seed gives the same interval every time
    mrrs = [1.0, 0.5, 0.0, 1 / 3, 1.0, 0.25, 0.0, 1.0, 0.2, 0.9]
    results = [_ci_result("a", str(n), 1, mrr) for n, mrr in enumerate(mrrs)]
    first = build_report(results, _CI_RECIPES, False)["rows"][0]["ci"]
    second = build_report(list(reversed(results)), _CI_RECIPES, False)["rows"][0]["ci"]
    third = build_report(results, _CI_RECIPES, False)["rows"][0]["ci"]
    assert first == third
    assert first["mrr"] == second["mrr"]  # input order must not change the interval


def test_report_ci_with_one_question_is_the_mean_on_both_sides():
    # experiments.report: one question gives [mean, mean]
    results = [_ci_result("a", "q1", repeat, mrr) for repeat, mrr in ((1, 0.5), (2, 1.0), (3, 0.0))]
    row = build_report(results, _CI_RECIPES, False)["rows"][0]
    assert row["ci"]["mrr"] == [row["mrr"], row["mrr"]] == [0.5, 0.5]


def test_report_ci_averages_repeats_before_resampling_questions():
    # experiments.report: each question is averaged over its repeats first. Every question here
    # averages 0.5, so resampling questions cannot move the mean; resampling raw runs would.
    results = [_ci_result("a", f"q{n}", repeat, float(repeat == 1)) for n in range(6) for repeat in (1, 2)]
    row = build_report(results, _CI_RECIPES, False)["rows"][0]
    assert row["ci"]["mrr"] == [0.5, 0.5]


def test_report_ci_resamples_questions_with_replacement_across_their_full_range():
    # experiments.report: two questions at 0 and 1; 1,000 resamples include all-0 and all-1 draws
    results = [_ci_result("a", "q0", 1, 0.0), _ci_result("a", "q1", 1, 1.0)]
    row = build_report(results, _CI_RECIPES, False)["rows"][0]
    assert row["ci"]["mrr"] == [0.0, 1.0]


def test_report_ci_stays_inside_the_range_of_question_means():
    mrrs = [0.2, 0.4, 0.6, 0.8, 0.3, 0.7]
    results = [_ci_result("a", str(n), 1, mrr) for n, mrr in enumerate(mrrs)]
    low, high = build_report(results, _CI_RECIPES, False)["rows"][0]["ci"]["mrr"]
    assert min(mrrs) <= low <= high <= max(mrrs)


def test_report_ci_includes_passed_when_the_run_has_answers():
    # experiments.report: with answers, passed also gets an interval
    results = [_ci_result("a", str(n), 1, mrr, passed=passed)
               for n, (mrr, passed) in enumerate(((1.0, True), (0.5, False), (1.0, True), (0.0, False)))]
    ci = build_report(results, _CI_RECIPES, True)["rows"][0]["ci"]
    assert set(ci) >= {"mrr", "hit_rate", "passed"}
    low, high = ci["passed"]
    assert 0.0 <= low <= 0.5 <= high <= 1.0


def test_report_ci_bounds_are_rounded_to_four_decimals():
    mrrs = [1 / 3, 1 / 7, 2 / 3, 1 / 9, 5 / 7, 1 / 6, 0.0, 1.0]
    results = [_ci_result("a", str(n), 1, mrr, hit=1 / (n + 2)) for n, mrr in enumerate(mrrs)]
    ci = build_report(results, _CI_RECIPES, False)["rows"][0]["ci"]
    for metric in ("mrr", "hit_rate"):
        assert isinstance(ci[metric], list) and len(ci[metric]) == 2
        for bound in ci[metric]:
            assert isinstance(bound, float)
            assert bound == round(bound, 4)


def test_report_ci_does_not_crash_when_errored_cases_have_no_mrr():
    # A failed case carries only an error: the interval still forms from the cases that scored
    results = [_ci_result("a", "q1", 1, 1.0), _ci_result("a", "q2", 1, 0.5), _ci_result("a", "q3", 1, None),
               _ci_result("b", "q1", 1, None), _ci_result("b", "q2", 1, None)]
    report = build_report(results, _CI_RECIPES, False)
    low, high = _row(report, "a")["ci"]["mrr"]
    assert 0.0 <= low <= high <= 1.0
    assert "ci" in _row(report, "b")  # a row where every case failed still renders
    assert "clear_winner" in report


def test_report_marks_the_top_row_clear_best_only_when_its_mrr_ci_is_above_the_next():
    # experiments.report: top low above next high -> clear_best and clear_winner
    results = [_ci_result("a", str(n), 1, 1.0) for n in range(5)] + [_ci_result("b", str(n), 1, 0.0) for n in range(5)]
    report = build_report(results, _CI_RECIPES, False)
    assert report["rows"][0]["retrieval_recipe"] == "a"
    assert report["rows"][0]["clear_best"] is True
    assert report["rows"][1]["clear_best"] is False
    assert report["clear_winner"] is True


def test_report_overlapping_intervals_mean_no_clear_winner():
    # experiments.report: overlapping MRR intervals -> every row clear_best False, clear_winner False
    a = [1.0, 0.0, 1.0, 0.0, 1.0, 0.5]
    b = [0.0, 1.0, 0.0, 1.0, 0.5, 0.5]
    results = [_ci_result("a", str(n), 1, m) for n, m in enumerate(a)] + [_ci_result("b", str(n), 1, m) for n, m in enumerate(b)]
    report = build_report(results, _CI_RECIPES, False)
    top, second = report["rows"]
    assert top["ci"]["mrr"][0] <= second["ci"]["mrr"][1]  # the intervals overlap
    assert [row["clear_best"] for row in report["rows"]] == [False, False]
    assert report["clear_winner"] is False


def test_report_single_row_is_not_a_clear_winner():
    results = [_ci_result("a", str(n), 1, 1.0) for n in range(5)]
    report = build_report(results, _CI_RECIPES, False)
    assert report["rows"][0]["clear_best"] is False
    assert report["clear_winner"] is False


def test_report_top_row_not_clear_best_when_only_lower_rows_separate():
    # The top row overlaps the second; the second separates from the third. The report has no clear winner.
    a = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    b = [0.0, 1.0, 1.0, 0.0, 1.0, 0.5]
    results = ([_ci_result("a", str(n), 1, m) for n, m in enumerate(a)] + [_ci_result("b", str(n), 1, m) for n, m in enumerate(b)]
               + [_ci_result("c", str(n), 1, 0.0) for n in range(6)])
    report = build_report(results, _CI_RECIPES, False)
    assert [row["retrieval_recipe"] for row in report["rows"]] == ["a", "b", "c"]
    assert report["rows"][0]["clear_best"] is False
    assert report["clear_winner"] is False


# -- experiments.default_repeats: 3 repeats when a recipe uses a model stage (Issue #7) --


def _retrieval_recipe(**stages) -> dict:
    base = {"policy": {"option": "retrieve_first"}, "mode": {"option": "fast"}, "transform": {"option": "none"},
            "search": {"option": "branches"}, "fusion": {"option": "rrf", "k": 60}, "graph_expansion": {"option": "off"},
            "rerankers": [{"option": "mmr", "lambda": 0.7}], "cutoff": {"option": "relative", "min_score": 0.0},
            "answer": {"option": "none"}, "judge": {"option": "none"}}
    return {"id": f"r{time.perf_counter_ns()}", "kind": "retrieval", "name": "R", "stages": {**base, **stages}}


def _default_repeats(recipes: list[dict]) -> int:
    from testbench import experiments

    return experiments.default_repeats(recipes)


def test_default_repeats_is_one_for_deterministic_recipes():
    assert _default_repeats([_retrieval_recipe(), _retrieval_recipe(rerankers=[{"option": "flashrank"}, {"option": "mmr"}])]) == 1


def test_default_repeats_is_three_when_a_reranker_in_the_chain_is_an_llm():
    llm = _retrieval_recipe(rerankers=[{"option": "mmr"}, {"option": "llm", "model": GEMMA}])
    assert _default_repeats([_retrieval_recipe(), llm]) == 3


def test_default_repeats_is_three_when_a_recipe_has_an_answer_model():
    assert _default_repeats([_retrieval_recipe(answer={"option": "model", "model": GEMMA})]) == 3


def test_default_repeats_is_three_when_a_query_transform_is_not_none():
    assert _default_repeats([_retrieval_recipe(transform={"option": "rewrite", "model": GEMMA})]) == 3


# -- review of Issue #7: one server-owned model-stage rule, and the errored-row interval --


def _ingestion_recipe(**stages) -> dict:
    base = {"chunking": {"option": "structure_aware"}, "summary": {"option": "first_words"}, "keywords": {"option": "word_tokens"},
            "questions": {"option": "none"}, "embedding": {"option": "model", "model": GEMMA}}
    return {"id": "i1", "kind": "ingestion", "name": "I", "stages": {**base, **stages}}


@pytest.mark.parametrize("stage", ["summary", "keywords", "questions"])
def test_default_repeats_is_three_for_model_enrichment(stage):
    assert _default_repeats([_ingestion_recipe(**{stage: {"option": "model", "model": GEMMA}})]) == 3


def test_default_repeats_is_three_for_agentic_chunking():
    assert _default_repeats([_ingestion_recipe(chunking={"option": "agentic", "model": GEMMA})]) == 3


def test_default_repeats_ignores_the_embedding_model():
    assert _default_repeats([_ingestion_recipe()]) == 1


def test_default_repeats_is_three_for_a_judge_model():
    assert _default_repeats([_retrieval_recipe(judge={"option": "model", "model": GEMMA})]) == 3


def test_recipe_listing_reports_uses_model_for_each_recipe(tmp_path):
    from testbench.experiments import with_uses_model

    listed = with_uses_model([_ingestion_recipe(), _retrieval_recipe(answer={"option": "model", "model": GEMMA})])
    assert [item["uses_model"] for item in listed] == [False, True]


def test_report_ci_for_a_row_where_every_case_errored_in_production_shape():
    errored = {"error": "boom", "mrr": 0.0, "hit_rate": 0.0, "passed": False}
    results = [{"ingestion_recipe": "i", "retrieval_recipe": "a", "repeat": 1, "case_id": f"q{n}", "metrics": dict(errored)} for n in range(3)]
    row = build_report(results, _CI_RECIPES, False)["rows"][0]
    assert row["errors"] == 3 and row["ci"]["mrr"] == [0.0, 0.0]
