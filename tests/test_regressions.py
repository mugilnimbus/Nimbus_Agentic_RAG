import base64
import io
import inspect
import itertools
import threading
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from application.jobs import Busy, JobQueue
from application.service import validate_settings
from chunking import ChunkingExtractor, search_tokens
from domain.agent import AgentMode, ConversationState, mode_policy
from domain.metadata import ChunkingStrategy, MetadataUnit, StorageTarget
from domain.retrieval import RetrievedUnit
from testbench.scoring import term_coverage
from ingestion.format_extraction import validate_base64
from ingestion.primary import PrimaryExtraction, PrimaryExtractor, PrimarySource, infer_input_kind, normalize_input_path
from llm import OpenAICompatibleClient
from prompts import PromptRepository
from retrieval import (
    MetadataFirstRetriever,
    RetrievalPlan,
    retrieval_plan,
)
from storage import MetadataStore, QdrantProjection, ResilientMetadataEmbedder, RuntimeStore
from tooling import NimbusMCPServer


def primary(name: str, text: str, path: str = "sample.txt", mime: str = "text/plain") -> PrimaryExtraction:
    return PrimaryExtraction(
        name, text.encode(), mime, path,
        [PrimarySource(path, text, mime, "checksum")],
    )


def test_chunking_strategies_and_database_targets_are_independent():
    assert [item.value for item in ChunkingStrategy] == [
        "fixed_size", "sentence", "paragraph", "recursive", "semantic", "structure_aware",
        "sliding_window", "parent_child", "agentic", "query_aware", "no_chunking",
    ]
    assert StorageTarget.parse_many(["graph", "vector", "graph", "sql"]) == ("graph", "vector", "sql")
    with pytest.raises(ValueError, match="at least one database"):
        StorageTarget.parse_many([])


def test_strategy_is_provenance_but_not_vector_search_text():
    unit = MetadataUnit(
        "asset", "unit", "version", "structure_aware", "function", "Install vLLM",
        "Installation steps", "content", keywords=["vllm"], hierarchy_path=["Guide"],
    )
    assert "structure_aware" not in unit.search_text()
    assert "Install vLLM" in unit.search_text()
    assert unit.manifest_dict()["chunking_strategy"] == "structure_aware"


def test_all_eleven_chunking_strategies_emit_complete_units():
    extractor = ChunkingExtractor(embed_text=lambda text: [float(len(text)), 1.0])
    sample = primary(
        "mixed", "# Install\nInstall the package with pip. It supports CUDA.\n\n"
        "# Configure\nSet the model name and server URL. Restart the service after saving.\n\n"
        "def start_server():\n    return 'ready'\n", "guide.md",
    )
    for strategy in ChunkingStrategy:
        units = extractor.extract(
            strategy, sample, f"asset_{strategy.value}", "version_test", ["vector", "graph", "sql"],
            {"fixed_size_words": 8, "sentence_max_words": 12, "paragraph_max_words": 12,
             "recursive_max_words": 12, "semantic_max_words": 16, "structure_max_words": 18,
             "sliding_window_words": 12, "sliding_window_overlap": 4, "parent_chunk_words": 24,
             "child_chunk_words": 10, "query_aware_max_words": 12,
             "query_patterns": ["How do I install it?"]},
        )
        assert units, strategy.value
        assert all(unit.chunking_strategy == strategy.value for unit in units)
        assert all(unit.storage_targets == ["vector", "graph", "sql"] for unit in units)
        assert all(unit.content.strip() for unit in units)
    parent_child = extractor.extract(
        ChunkingStrategy.PARENT_CHILD, sample, "asset_parent", "version_test", ["graph"],
        {"parent_chunk_words": 24, "child_chunk_words": 10},
    )
    assert {unit.unit_type for unit in parent_child} == {"parent", "child"}
    assert any(unit.parent_unit_id for unit in parent_child)


@pytest.mark.parametrize(
    ("strategy", "databases"),
    [
        (strategy, list(combo))
        for strategy in ChunkingStrategy
        for size in range(1, 4)
        for combo in itertools.combinations(["vector", "graph", "sql"], size)
    ],
)
def test_all_77_strategy_database_combinations(strategy, databases):
    units = ChunkingExtractor().extract(
        strategy,
        primary("matrix", "Alpha is one topic. Beta is another topic.\n\nGamma is a final paragraph."),
        f"asset_{strategy.value}_{'_'.join(databases)}", "version_matrix", databases,
        {"fixed_size_words": 5, "sentence_max_words": 8, "paragraph_max_words": 8,
         "recursive_max_words": 8, "sliding_window_words": 8, "sliding_window_overlap": 2,
         "parent_chunk_words": 12, "child_chunk_words": 5},
    )
    assert units
    assert {tuple(unit.storage_targets) for unit in units} == {tuple(databases)}


def test_mcp_registry_exposes_exactly_two_simple_tools():
    definitions = NimbusMCPServer.response_tools()
    assert [tool["name"] for tool in definitions] == ["retrieve_data", "ingest_data"]
    assert definitions[0]["parameters"]["required"] == ["query"]
    assert definitions[1]["parameters"]["properties"]["chunking_strategy"]["enum"] == [
        "fixed_size", "sentence", "paragraph", "recursive", "semantic", "structure_aware",
        "sliding_window", "parent_child", "agentic", "query_aware", "no_chunking",
    ]
    assert definitions[1]["parameters"]["properties"]["databases"]["items"]["enum"] == ["vector", "graph", "sql"]


def test_direct_mcp_retrieval_uses_the_saved_database_selection():
    captured = []

    def retrieve(_query, context):
        captured.append(context.retrieval_databases)
        return {"status": "success", "sources": []}

    server = NimbusMCPServer(
        retrieve,
        lambda payload: payload,
        default_databases=lambda: ["graph", "sql"],
    )

    server.call("retrieve_data", {"query": "dependency"})

    assert captured == [("graph", "sql")]


def test_embedding_fallback_never_writes_wrong_dimensions():
    def unavailable(_text):
        raise RuntimeError("embedding service down")

    embedder = ResilientMetadataEmbedder(unavailable, dimensions=384)
    embedder.set_expected_dimension(768)
    with pytest.raises(RuntimeError, match="embedding service down"):
        embedder("metadata")

    compatible = ResilientMetadataEmbedder(unavailable, dimensions=384)
    compatible.set_expected_dimension(384)
    assert len(compatible("metadata")) == 384


def test_detail_fallback_queries_every_referenced_store():
    class DetailVectors:
        @staticmethod
        def search(_query, _limit, _filters):
            return [{"content": "vector result"}]

    class Store:
        detail_vectors = DetailVectors()

        @staticmethod
        def search_sql_rows(_unit_id, _query, max_rows=250):
            return "sql result"

        @staticmethod
        def graph_expand(_unit_ids, _limit):
            return [{"unit_id": "neighbor"}]

        @staticmethod
        def fetch_detail(_metadata, databases=None):
            return "graph result"

        @staticmethod
        def asset(_asset_id):
            return {"name": "Asset"}

    retriever = MetadataFirstRetriever(Store())
    units, _used = retriever.detail_fallback("exact value", [{
        "unit_id": "unit_1", "asset_id": "asset_1", "title": "Unit", "unit_type": "table",
        "chunking_strategy": "structure_aware", "store_refs": {
            "sql": {"unit_id": "unit_1"}, "graph": {"unit_id": "unit_1"},
            "vector": {"point_id": "point_1"},
        },
    }], [], RetrievalPlan())
    text = units[0].text
    assert "sql result" in text
    assert "graph result" in text
    assert "vector result" in text


def test_detail_fallback_queries_only_selected_retrieval_databases():
    calls = []

    class DetailVectors:
        @staticmethod
        def search(_query, _limit, _filters):
            calls.append("vector")
            return [{"content": "vector result"}]

    class Store:
        detail_vectors = DetailVectors()

        @staticmethod
        def search_sql_rows(_unit_id, _query, max_rows=250):
            calls.append("sql")
            return "sql result"

        @staticmethod
        def graph_expand(_unit_ids, _limit):
            calls.append("graph")
            return []

        @staticmethod
        def asset(_asset_id):
            return {"name": "Asset"}

    retriever = MetadataFirstRetriever(Store())
    units, _used = retriever.detail_fallback(
        "exact value",
        [{
            "unit_id": "unit_1", "asset_id": "asset_1", "title": "Unit",
            "unit_type": "table", "chunking_strategy": "structure_aware",
            "store_refs": {
                "sql": {"unit_id": "unit_1"},
                "graph": {"unit_id": "unit_1"},
                "vector": {"point_id": "point_1"},
            },
        }],
        [],
        RetrievalPlan(databases=("sql",)),
    )

    assert calls == ["sql"]
    assert units[0].text.endswith("sql result")


def test_retrieval_plan_keeps_fast_mode_free_of_model_stages_and_clamps_values():
    # retrieval.plan: fast mode turns off transforms, reranking, and graph expansion
    settings = {
        "reranker": "llm",
        "query_transform": "hyde",
        "graph_expansion": "always",
        "reranker_candidate_pool": 99,
        "reranker_max_tokens": 99,
        "reranker_temperature": 9,
    }

    fast = retrieval_plan(settings, "fast")
    assert (fast.reranker, fast.query_transform, fast.graph_expansion) == ("none", "none", "off")
    deep = retrieval_plan(settings, "deep")
    assert (deep.reranker, deep.query_transform, deep.graph_expansion) == ("llm", "hyde", "always")
    assert (deep.candidate_pool, deep.reranker_max_tokens, deep.reranker_temperature) == (40, 128, 2.0)


def test_search_tokens_drop_terminal_punctuation_but_keep_internal_separators():
    assert search_tokens("how to install vllm..?") == ["how", "to", "install", "vllm"]
    assert search_tokens("v0.5.0 foo.bar pre-commit") == ["v0.5.0", "foo.bar", "pre-commit"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ('"C:\\Docs\\UV"', "C:\\Docs\\UV"),
        ("'C:\\Docs\\UV'", "C:\\Docs\\UV"),
        ("file:///C:/Docs/UV", "C:/Docs/UV"),
    ],
)
def test_windows_input_paths_are_normalized(value, expected):
    assert normalize_input_path(value) == expected


def test_invalid_base64_has_a_validation_error():
    with pytest.raises(ValueError, match="not valid base64"):
        validate_base64("not base64!", "PDF")


@pytest.mark.parametrize(
    ("name", "mime_type", "declared_type", "expected"),
    [
        ("manual.pdf", "application/octet-stream", None, "pdf"),
        ("Custom display label", "application/pdf", None, "pdf"),
        ("Custom display label", "image/png", None, "image"),
        ("Custom display label", "application/octet-stream", "audio", "audio"),
        ("Custom display label", "application/pdf; charset=binary", None, "pdf"),
    ],
)
def test_input_kind_uses_extension_mime_and_canonical_api_hint(name, mime_type, declared_type, expected):
    assert infer_input_kind(name, mime_type, declared_type) == expected


def test_upload_keeps_display_label_separate_from_source_filename(monkeypatch):
    captured = {}

    def fake_document_text(payload, _ai, _workers, _progress):
        captured.update(payload)
        return "Extracted PDF text"

    monkeypatch.setattr("ingestion.primary.document_text_from_payload", fake_document_text)
    extractor = PrimaryExtractor(extraction_ai=None)
    result = extractor.extract({
        "name": "vLLM Document",
        "source_name": "vllm-paper.pdf",
        "file_data": base64.b64encode(b"%PDF-test").decode("ascii"),
        "mime_type": "application/pdf",
    })

    assert result.name == "vLLM Document"
    assert result.original_filename == "vllm-paper.pdf"
    assert result.sources[0].path == "vllm-paper.pdf"
    assert captured["file_type"] == "pdf"


def test_path_ingestion_honors_display_name_without_changing_original_filename(tmp_path: Path):
    source = tmp_path / "physical-name.txt"
    source.write_text("Path ingestion display-name regression.", encoding="utf-8")

    result = PrimaryExtractor(extraction_ai=None).extract({
        "path": str(source),
        "name": "Human-friendly asset name",
    })

    assert result.name == "Human-friendly asset name"
    assert result.original_filename == "physical-name.txt"
    assert result.sources[0].path == "physical-name.txt"


def test_directory_ingestion_honors_display_name_without_changing_archive_name(tmp_path: Path):
    root = tmp_path / "physical-folder"
    root.mkdir()
    (root / "readme.md").write_text("# Fixture", encoding="utf-8")

    result = PrimaryExtractor(extraction_ai=None).extract({
        "path": str(root),
        "name": "Human-friendly folder asset",
    })

    assert result.name == "Human-friendly folder asset"
    assert result.original_filename == "physical-folder.zip"
    assert result.is_directory is True


def test_runtime_store_round_trip_and_cascade(tmp_path: Path):
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    session = store.create_session("Regression")
    message = store.add_message(
        session["id"], "user", "hello", {"binary": base64.b64encode(b"x").decode("ascii")}
    )
    assert store.messages(session["id"])[0]["metadata"] == message["metadata"]
    initial_state = store.agent_state(session["id"])
    assert initial_state == {"revision": 0}
    saved_state = store.save_agent_state(
        session["id"], {"active_topic": "vLLM", "turn_count": 1}, expected_revision=0
    )
    assert saved_state == {"active_topic": "vLLM", "turn_count": 1, "revision": 1}
    assert store.agent_state(session["id"]) == saved_state
    with pytest.raises(RuntimeError, match="changed while this turn was running"):
        store.save_agent_state(session["id"], {"active_topic": "uv"}, expected_revision=0)
    store.delete_session(session["id"])
    assert store.sessions() == []


def test_evaluation_required_terms_tolerate_number_words_hyphens_and_small_modifiers():
    answer = (
        "The controller captures eighteen dark frames. The warranty is 28-month. "
        "Calibration runs every 160 operating hours. A certificate is expiring."
    )

    assert term_coverage(["18", "28 months", "160 hours", "expired"], answer) == 1.0


def test_conversation_state_persists_provider_state_mode_and_sources():
    unit = RetrievedUnit("unit_1", "asset_1", "vLLM.pdf", "document", "paragraph", "Install", "text", 0.9)
    state = ConversationState(turn_count=1, previous_response_id="resp_old").complete_response(
        "Can I install it on Windows?", "Use WSL.", "resp_new", AgentMode.DEEP,
        ["retrieve_data", "retrieve_data"], [unit],
    )

    assert state.turn_count == 2
    assert state.previous_response_id == "resp_new"
    assert state.last_mode == "deep"
    assert state.last_tool_calls == ["retrieve_data"]
    assert state.source_asset_names == ["vLLM.pdf"]
    assert mode_policy("fast").max_retrieval_calls == 1
    assert mode_policy("balanced").max_detail_fallbacks == 1


def test_runtime_settings_expose_all_safe_control_sections(tmp_path: Path):
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    settings = store.settings()
    assert set(settings) == {"models", "generation", "ingestion", "retrieval"}
    assert settings["generation"]["response_temperature"] == 0.6
    assert settings["models"]["context_length"] == 65536
    assert settings["ingestion"]["semantic_similarity_threshold"] == 0.62
    assert settings["ingestion"]["ingestion_concurrency"] == 4
    assert settings["ingestion"]["storage_writer_concurrency"] == 3
    assert settings["ingestion"]["embedding_concurrency"] == 2
    assert settings["ingestion"]["embedding_batch_size"] == 64
    assert settings["retrieval"]["default_mode"] == "balanced"
    assert settings["retrieval"]["databases"] == ["vector", "graph", "sql"]
    assert settings["retrieval"]["source_max_chars"] == 12000
    assert "original_fallback" not in settings["retrieval"]
    assert settings["retrieval"]["reranker"] == "none"
    assert settings["retrieval"]["search_scope"] == "hybrid"
    assert settings["retrieval"]["fusion"] == "rrf"
    assert settings["retrieval"]["reranker_candidate_pool"] == 12


def test_runtime_store_drops_the_stale_evaluation_settings_row_on_open(tmp_path: Path):
    # storage.runtime migration: the retired evaluation section is deleted, and every other section is kept
    import json
    import sqlite3

    path = tmp_path / "runtime.sqlite"
    RuntimeStore(path).update_settings({"retrieval": {"top_k": 9}})
    with sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT INTO settings(section,value_json,updated_at) VALUES('evaluation',?,0)",
            (json.dumps({"judge_enabled": True}),),
        )
    RuntimeStore(path)
    with sqlite3.connect(path) as connection:
        sections = {row[0] for row in connection.execute("SELECT section FROM settings")}
    assert sections == {"models", "generation", "ingestion", "retrieval"}
    assert RuntimeStore(path).settings()["retrieval"]["top_k"] == 9


def test_settings_validation_refuses_unknown_retrieval_choices():
    # application.validate_settings: an unknown choice is refused, not replaced
    with pytest.raises(ValueError, match="fusion must be one of"):
        validate_settings({"retrieval": {"fusion": "sum"}})


def test_settings_validation_protects_embedding_model_and_clamps_values():
    with pytest.raises(ValueError, match="requires a vector reindex"):
        validate_settings({"models": {"embedding_model": "different"}}, "current")
    with pytest.raises(ValueError, match="cannot be selected"):
        validate_settings({"models": {"chat_model": "current", "embedding_model": "current"}}, "current")
    with pytest.raises(ValueError, match="reranker model"):
        validate_settings(
            {"retrieval": {"reranker_model": "current"}},
            "current",
        )
    validated = validate_settings({
        "models": {"chat_model": "chat", "image_model": "vision", "embedding_model": "current", "reasoning_effort": "medium", "inference_concurrency": 999, "context_length": 999999},
        "generation": {"response_temperature": 9, "answer_max_tokens": 999999},
        "ingestion": {
            "ingestion_concurrency": 999,
            "max_queued_ingestions": 0,
            "extraction_workers": 999,
            "storage_writer_concurrency": 999,
            "embedding_concurrency": 999,
            "embedding_batch_size": 999,
        },
        "retrieval": {
            "default_mode": "deep",
            "databases": ["sql", "vector"],
            "top_k": 9,
            "source_max_chars": 9999999,
            "metadata_embedding_fallback": False,
            "reranker": "mmr",
            "reranker_model": "reranker",
            "reranker_candidate_pool": 2,
            "reranker_max_tokens": 99999,
            "reranker_temperature": -1,
        },
        "evaluation": {"default_mode": "fast", "pass_threshold": 4, "max_cases_per_run": 9999},
    }, "current")
    assert validated["generation"]["response_temperature"] == 2.0
    assert validated["generation"]["answer_max_tokens"] == 32768
    assert validated["models"]["inference_concurrency"] == 32
    assert validated["models"]["context_length"] == 262144
    assert validated["ingestion"]["ingestion_concurrency"] == 32
    assert validated["ingestion"]["max_queued_ingestions"] == 1
    assert validated["ingestion"]["extraction_workers"] == 32
    assert validated["ingestion"]["storage_writer_concurrency"] == 6
    assert validated["ingestion"]["embedding_concurrency"] == 16
    assert validated["ingestion"]["embedding_batch_size"] == 256
    assert validated["retrieval"]["default_mode"] == "deep"
    assert validated["retrieval"]["databases"] == ["sql", "vector"]
    assert validated["retrieval"]["source_max_chars"] == 100000
    assert validated["retrieval"]["metadata_embedding_fallback"] is False
    assert validated["retrieval"]["reranker"] == "mmr"
    assert validated["retrieval"]["reranker_model"] == "reranker"
    assert validated["retrieval"]["reranker_candidate_pool"] == 9
    assert validated["retrieval"]["reranker_max_tokens"] == 4096
    assert validated["retrieval"]["reranker_temperature"] == 0.0
    assert "evaluation" not in validated
    with pytest.raises(ValueError, match="at least one database"):
        validate_settings({"retrieval": {"databases": []}}, "current")


def test_job_queue_runs_bounded_parallel_ingestions_and_reserves_sources(tmp_path: Path):
    store = RuntimeStore(tmp_path / "jobs.sqlite")
    jobs = JobQueue(store, max_workers=3, max_queued=10)
    release = threading.Event()
    lock = threading.Lock()
    started = threading.Event()
    active = 0
    maximum = 0

    def work(argument, _job_id):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
            if maximum == 3:
                started.set()
        release.wait(2)
        with lock:
            active -= 1
        return {"value": argument["value"]}

    job_ids = [
        jobs.queue(
            "ingest",
            f"asset {index}",
            work,
            {"value": index},
            resource_key=f"asset:{index}",
        )
        for index in range(6)
    ]
    assert started.wait(2)
    assert jobs.status()["active"] == 3
    with pytest.raises(Busy, match="already queued"):
        jobs.queue("ingest", "duplicate", work, {"value": 99}, resource_key="asset:0")
    release.set()
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if all(jobs.job(job_id)["status"] == "complete" for job_id in job_ids):
            break
        time.sleep(0.02)
    assert maximum == 3
    assert all(jobs.job(job_id)["status"] == "complete" for job_id in job_ids)
    assert jobs.status()["reserved_sources"] == 0


def test_embedding_batches_respect_configured_concurrency():
    client = OpenAICompatibleClient("http://127.0.0.1:1/v1", "test", "chat", "embed")
    client.configure_embeddings(concurrency=2, batch_size=2)
    lock = threading.Lock()
    active = 0
    maximum = 0

    class Embeddings:
        def create(self, *, input, **_kwargs):
            nonlocal active, maximum
            values = input if isinstance(input, list) else [input]
            with lock:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.04)
            with lock:
                active -= 1
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=index, embedding=[float(len(value)), 1.0])
                    for index, value in enumerate(values)
                ]
            )

    client._client = SimpleNamespace(embeddings=Embeddings())
    vectors = client.embed_texts(["a", "bb", "ccc", "dddd", "eeeee", "ffffff"])
    assert len(vectors) == 6
    assert maximum == 2
    assert client.embedding_status() == {
        "concurrency": 2,
        "batch_size": 2,
        "active_requests": 0,
    }


def test_qdrant_collection_creation_is_single_flight_for_parallel_ingestion():
    projection = QdrantProjection(
        "http://127.0.0.1:6333",
        "parallel-details",
        lambda _text: [0.1, 0.2],
    )
    calls = []
    calls_lock = threading.Lock()
    ready = threading.Barrier(8)

    def request(method, _path, _payload=None, **_kwargs):
        with calls_lock:
            calls.append(method)
        if method == "GET":
            raise RuntimeError("Qdrant HTTP 404: not found")
        return {"result": True}

    projection.request = request

    def ensure():
        ready.wait()
        projection.ensure_collection(2)

    threads = [threading.Thread(target=ensure) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)

    assert all(not thread.is_alive() for thread in threads)
    assert calls.count("PUT") == 1
    assert projection._dimension == 2


def test_metadata_persistence_uses_detail_and_projection_barriers():
    store = MetadataStore.__new__(MetadataStore)
    units = [
        SimpleNamespace(
            unit_id=f"unit_{index}",
            storage_targets=["vector", "graph", "sql"],
            store_refs={},
        )
        for index in range(2)
    ]
    manifest = SimpleNamespace(
        asset_id="asset_parallel",
        version_id="version_parallel",
        source={},
        units=units,
        to_json=lambda: b"{}",
    )
    lock = threading.Lock()
    detail_active = 0
    detail_maximum = 0
    projection_active = 0
    projection_maximum = 0

    def detail(target):
        def run(_units, **_options):
            nonlocal detail_active, detail_maximum
            with lock:
                detail_active += 1
                detail_maximum = max(detail_maximum, detail_active)
            time.sleep(0.04)
            with lock:
                detail_active -= 1
            return {
                unit.unit_id: {target: {"unit_id": unit.unit_id}}
                for unit in units
            }
        return run

    def projection():
        nonlocal projection_active, projection_maximum
        assert detail_active == 0
        assert all(set(unit.store_refs) == {"vector", "graph", "sql"} for unit in units)
        with lock:
            projection_active += 1
            projection_maximum = max(projection_maximum, projection_active)
        time.sleep(0.04)
        with lock:
            projection_active -= 1

    store._persist_sql_details = detail("sql")
    store._persist_vector_details = detail("vector")
    store._persist_graph_details = detail("graph")
    store._persist_graph = lambda _manifest: projection()
    store._persist_metadata_vectors = lambda _units: projection()
    store._persist_registry = lambda _manifest, manifest_key: projection()
    store._update_manifest_key = lambda _asset_id, _manifest_key: None
    store.file_store = SimpleNamespace(put_at=lambda *_args: None)

    store.persist(manifest, settings={"storage_writer_concurrency": 3})

    assert detail_maximum == 3
    assert projection_maximum == 3
    assert manifest.source["manifest_key"].endswith("manifest.json")


def test_runtime_store_groups_execution_steps_and_mirrors_timing_logs(tmp_path: Path):
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    execution_id = store.start_execution(
        "retrieval", "what is uv", metadata={"source": "test"}
    )
    store.record_execution_step(
        execution_id,
        "retrieval",
        "metadata_search",
        12.5,
        detail="Search metadata projections",
        metadata={"results": 3},
    )
    completed = store.complete_execution(
        execution_id, summary={"sources": 3, "route": "retrieval"}
    )
    assert completed["status"] == "complete"
    assert completed["step_count"] == 1
    assert completed["steps"][0]["duration_ms"] == 12.5
    assert completed["steps"][0]["metadata"] == {"results": 3}
    assert store.executions("retrieval")[0]["summary"]["sources"] == 3
    assert store.timings(component="retrieval", window_minutes=1)[0]["operation"] == "metadata_search"
    assert store.logs(component="retrieval")[0]["context"]["execution_id"] == execution_id


def test_runtime_store_filters_structured_component_interactions(tmp_path: Path):
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    store.log_interaction(
        category="tool",
        subcategory="retrieve_data",
        source_component="lmstudio",
        target_component="mcp",
        event="tool_started",
        message="retrieve_data started",
        interaction_id="call_test_1",
        status="running",
    )
    store.log_interaction(
        category="database",
        subcategory="qdrant",
        source_component="metadata_store",
        target_component="qdrant",
        event="search",
        message="Vector metadata search completed",
        interaction_id="query_test_1",
        duration_ms=12.5,
        status="success",
    )

    tool_logs = store.logs(category="tool", subcategory="retrieve_data")
    database_logs = store.logs(
        category="database", target_component="qdrant", status="success"
    )
    facets = store.log_facets()

    assert tool_logs[0]["interaction_id"] == "call_test_1"
    assert database_logs[0]["duration_ms"] == 12.5
    assert "retrieve_data" in facets["subcategories"]["tool"]
    assert "qdrant" in facets["subcategories"]["database"]
    assert "lmstudio" in facets["sources"]
    assert "qdrant" in facets["targets"]
    assert "success" in facets["statuses"]


def test_only_metadata_store_cleanup_accepts_partial_unit_ids():
    assert list(inspect.signature(MetadataStore.delete_asset).parameters) == [
        "self", "asset_id", "unit_ids"
    ]
    assert list(inspect.signature(QdrantProjection.delete_asset).parameters) == ["self", "asset_id"]


def test_missing_qdrant_collection_is_empty_without_false_error_telemetry(monkeypatch):
    interactions = []
    projection = QdrantProjection(
        "http://qdrant.invalid",
        "missing",
        lambda _text: [0.0],
        interaction_sink=lambda *args, **kwargs: interactions.append((args, kwargs)),
    )

    def missing_collection(_request, timeout):
        raise urllib.error.HTTPError(
            "http://qdrant.invalid/collections/missing",
            404,
            "Not Found",
            None,
            io.BytesIO(b'{"status":"not found"}'),
        )

    monkeypatch.setattr("storage.metadata.urllib.request.urlopen", missing_collection)

    assert projection.status() == {
        "status": "empty",
        "collection": "missing",
        "points_count": 0,
    }
    assert interactions[-1][0][3] == "success"
    assert interactions[-1][0][4]["http_status"] == 404


def test_prompt_repository_renders_files_and_rejects_missing_values():
    prompts = PromptRepository()
    assert {prompt["id"] for prompt in prompts.catalog()} == {
        "assistant/nimbus_system.md",
        "assistant/stateful_agent_routing.md",
        "chat/image_analysis_default_query.md",
        "ingestion/chunking/agentic_chunking_request.md",
        "ingestion/chunking/agentic_chunking_system.md",
        "ingestion/document_vision/source_extraction_request.md",
        "ingestion/document_vision/source_extraction_system.md",
    }
    rendered = prompts.render(
        "assistant/stateful_agent_routing", mode="balanced", max_retrieval_calls=2,
        max_detail_fallbacks=1, retrieval_databases="Vector + SQL",
        session_context="Previous topic: uv",
    )
    assert "query reaches you before any retrieval" in rendered
    assert "Maximum retrieve_data calls this turn: 2" in rendered
    assert "Retrieval databases enabled for this turn: Vector + SQL" in rendered
    assert "There is no original-file fallback" in rendered
    assert "Chunking strategies affect boundaries" in rendered
    assert "For every knowledge-seeking request, call retrieve_data" in rendered
    assert "Do not answer these from pretrained memory" in rendered
    assert "stateful AI assistant" in prompts.text("assistant/nimbus_system")
    assert "use retrieval for knowledge-seeking requests" in prompts.text(
        "assistant/nimbus_system"
    )
    assert prompts.system().startswith("You are Nimbus")
    with pytest.raises(ValueError, match="Missing prompt values"):
        prompts.render("assistant/stateful_agent_routing", mode="fast")


def test_prompt_repository_catalog_updates_and_resets_safe_overrides(tmp_path: Path):
    prompt_root = tmp_path / "prompts"
    override_root = tmp_path / "overrides"
    (prompt_root / "agents").mkdir(parents=True)
    (prompt_root / "agents" / "runtime.md").write_text(
        "Default instructions for {{topic}}.\n", encoding="utf-8"
    )
    (prompt_root / "policy.json").write_text(
        '{"enabled": true}\n', encoding="utf-8"
    )
    prompts = PromptRepository(prompt_root, override_root)

    catalog = prompts.catalog()
    assert [prompt["id"] for prompt in catalog] == ["agents/runtime.md", "policy.json"]
    original = catalog[0]
    assert original["source"] == "default"
    assert original["placeholders"] == ["topic"]

    updated = prompts.update(
        original["id"],
        "Customized instructions for {{topic}}.",
        original["revision"],
    )
    assert updated["source"] == "custom"
    assert prompts.render("agents/runtime", topic="retrieval") == (
        "Customized instructions for retrieval."
    )
    assert (override_root / "agents" / "runtime.md").is_file()

    with pytest.raises(ValueError, match="changed after it was loaded"):
        prompts.update(updated["id"], "Another {{topic}}.", original["revision"])
    with pytest.raises(ValueError, match="Template variables must remain unchanged"):
        prompts.update(updated["id"], "Broken instructions.", updated["revision"])

    restored = prompts.reset(updated["id"], updated["revision"])
    assert restored["source"] == "default"
    assert prompts.text("agents/runtime") == "Default instructions for {{topic}}."
    assert not (override_root / "agents" / "runtime.md").exists()


def test_prompt_repository_rejects_unknown_paths_and_invalid_json(tmp_path: Path):
    prompt_root = tmp_path / "prompts"
    prompt_root.mkdir()
    (prompt_root / "policy.json").write_text('{"enabled": true}\n', encoding="utf-8")
    prompts = PromptRepository(prompt_root, tmp_path / "overrides")
    current = prompts.prompt("policy.json")

    with pytest.raises(ValueError, match="Invalid prompt ID"):
        prompts.update("../outside.md", "No.", None)
    with pytest.raises(ValueError, match="JSON"):
        prompts.update("policy.json", "[]", current["revision"])


def test_retrieve_tool_contract_prioritizes_all_knowledge_seeking_requests():
    tool = NimbusMCPServer.response_tools()[0]
    assert tool["name"] == "retrieve_data"
    assert "definitions" in tool["description"]
    assert "technical questions" in tool["description"]
    assert "model memory" in tool["description"]
