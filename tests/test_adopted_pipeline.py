"""Contract tests of nimbus.app adopt, stale, and reindex, and of the one cross-origin route."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from api.server import handler_for
from application.adopted import AdoptedPipeline, AppHooks, PipelineRefused, PipelineStore
from application.default_recipes import ingestion_recipe, retrieval_recipe
from connections import ModelConnection, ModelConnections, SqliteConnectionStore, StructuredOutputMethod
from tests.test_testbench import FakeEndpoint, FakePipeline, FakeRetriever

OLD = {"connection": "default", "model": "embed-old"}
NEW = {"connection": "default", "model": "embed-new"}
ASSET = {"asset_id": "asset_1", "name": "Doc"}


class Vectors:
    def __init__(self):
        self.cleared = 0

    def clear(self):
        self.cleared += 1

    def payloads(self):
        return []


def make(tmp_path, endpoint=None, environment=None, hooks=None):
    endpoint = endpoint or FakeEndpoint()
    database = tmp_path / "runtime.sqlite"
    connections = ModelConnections(SqliteConnectionStore(database), endpoint, environment or {}, lambda host: ["93.184.216.34"],
                                   ModelConnection("default", "http://127.0.0.1:1234/v1", "", StructuredOutputMethod.AUTO))
    metadata = SimpleNamespace(metadata_vectors=Vectors(), detail_vectors=Vectors(), original_for_asset=lambda asset_id: (b"text", "text/plain"),
                               detail_chunks=lambda: [])
    embedder = SimpleNamespace(primary=None, fallback_enabled=True, locked_mode="x")
    pipeline = AdoptedPipeline(PipelineStore(database), connections, FakePipeline("one\n\ntwo"), FakeRetriever({"metadata_vector": ["u1"]}),
                               metadata, embedder, lambda: "chat-default", lambda: "embed-old", tmp_path / "flashrank", hooks)
    return pipeline, metadata, embedder, endpoint


def body(embedding=NEW, connections=None, **retrieval):
    return {"ingestion": {"name": "I", "stages": {"embedding": {"option": "model", "model": embedding}}},
            "retrieval": {"name": "R", "stages": retrieval}, "connections": connections or [], "source": "I x R"}


def test_adopt_refuses_a_stage_outside_the_catalog(tmp_path):
    # app.adopt_valid: both recipes pass the stage catalog
    pipeline, *_ = make(tmp_path)
    with pytest.raises(PipelineRefused, match="option must be one of"):
        pipeline.adopt(body(fusion={"option": "magic"}), [])
    assert not pipeline.active


def test_adopt_refuses_a_public_http_connection(tmp_path):
    # app.adopt_valid: every named connection passes the connection safety check
    pipeline, *_ = make(tmp_path)
    public = [{"name": "hosted", "base_url": "http://api.example.com/v1", "structured_output": "auto", "models": ["m"]}]
    with pytest.raises(PipelineRefused, match="must use https"):
        pipeline.adopt(body(connections=public, answer={"option": "model", "model": {"connection": "hosted", "model": "m"}}), [])
    assert not pipeline.active


def test_adopt_with_no_assets_uses_the_new_embedding_at_once(tmp_path):
    # app.stale: no old index to keep
    pipeline, metadata, embedder, _ = make(tmp_path)
    status = pipeline.adopt(body(), [])
    assert status["index_embedding"] == NEW and not status["embedding_pending"]
    assert metadata.detail_vectors.cleared == 1 and embedder.fallback_enabled is False


def test_adopt_with_assets_keeps_the_old_index_until_reindex(tmp_path):
    # app.stale branch "changed", and app.reindex rule: chat answers from the old index
    pipeline, metadata, *_ = make(tmp_path)
    status = pipeline.adopt(body(), [ASSET])
    assert status["index_embedding"] == OLD and status["embedding_pending"]
    assert [item["asset_id"] for item in status["stale_assets"]] == ["asset_1"]
    assert metadata.detail_vectors.cleared == 0


def test_reindex_clears_vectors_and_switches_a_changed_embedding(tmp_path):
    # app.reindex rule: a different embedding model clears the app vectors first
    pipeline, metadata, *_ = make(tmp_path)
    pipeline.adopt(body(), [ASSET])
    pipeline.prepare_reindex()
    status = pipeline.status([ASSET])
    assert metadata.metadata_vectors.cleared == 1 and status["index_embedding"] == NEW and not status["embedding_pending"]
    assert pipeline.reindex_payload(ASSET)["file_data"] == "dGV4dA=="


def test_ingest_marks_the_asset_current_only_with_the_wanted_embedding(tmp_path):
    # app.stale: an upload before re-index keeps the old embedding, so it stays stale
    pipeline, *_ = make(tmp_path)
    pipeline.adopt(body(), [ASSET])
    pipeline.ingest({"name": "Doc"})
    assert len(pipeline.status([ASSET])["stale_assets"]) == 1
    pipeline.prepare_reindex()
    pipeline.ingest({"name": "Doc"})
    assert pipeline.status([ASSET])["stale_assets"] == []


def test_adopted_chat_keeps_the_agent_result_shape_and_streams(tmp_path):
    # answer on the adopted pipeline: same result as the app agent; retrieval-only recipes use the default chat model
    endpoint = FakeEndpoint()
    endpoint.chat_model.replies[:] = [AIMessage("Port 7443 [1].")]
    pipeline, *_ = make(tmp_path, endpoint)
    pipeline.adopt(body(), [])
    events: list[dict] = []
    result = pipeline.run("Which port?", "earlier turn", {"retrieval": {"max_agent_steps": 6}}, mode="fast", event_sink=events.append)
    assert result["answer"] == "Port 7443 [1]." and result["mode"] == "fast" and result["route"] == "agentic_tools"
    assert result["units"][0].unit_id == "u1" and result["conversation_state"]["turn_count"] == 1
    kinds = [event["type"] for event in events]
    assert kinds[0] == "turn.started" and "assistant.delta" in kinds and kinds[-1] == "turn.completed"
    assert "earlier turn" in str(endpoint.chat_model.seen[-1][0].content)




def settings(**retrieval):
    return {"retrieval": {"default_mode": "balanced", "max_agent_steps": 6, **retrieval},
            "generation": {"response_temperature": 0.6, "answer_max_tokens": 900}, "models": {"reasoning_effort": "none"}}


def test_default_recipes_follow_the_app_settings():
    # core.ingest.resolve and core.answer: with no adopted pipeline, the recipes come from the app settings
    ingestion = ingestion_recipe({"chunking_strategy": "sliding_window", "sliding_window_overlap": 40,
                                  "databases": ["sql"], "ocr_enabled": False}, "embed-old")["stages"]
    assert ingestion["chunking"] == {"option": "sliding_window", "overlap_words": 40}
    assert ingestion["stores"]["databases"] == ["sql"] and ingestion["extraction"]["ocr"] is False
    wanted = {"reranker": "llm", "query_transform": "hyde", "reranker_model": "helper", "top_k": 4}
    balanced = retrieval_recipe(wanted, "balanced", "chat", ("vector",))["stages"]
    assert balanced["transform"]["model"]["model"] == "helper" and balanced["rerankers"][0]["option"] == "llm"
    assert balanced["search"]["databases"] == ["vector"] and balanced["context"]["top_k"] == 4
    fast = retrieval_recipe(wanted, "fast", "chat")["stages"]
    assert fast["transform"] == {"option": "none"} and fast["rerankers"] == [] and fast["graph_expansion"] == {"option": "off"}


def test_default_ingestion_keeps_the_chunker_output_and_is_not_marked_adopted(tmp_path):
    pipeline, *_ = make(tmp_path)
    result = pipeline.ingest({"name": "Doc", "chunking_strategy": "paragraph", "databases": ["vector"],
                              "contextual_chunk_headers": True})
    persisted = pipeline._ingestion._pipeline.persisted
    assert result["asset_id"] == "asset_1" and "indexed_units" not in result
    assert persisted and all("embedded_text" not in unit.attributes for unit in persisted)
    assert pipeline._ingestion._pipeline.payloads[-1]["contextual_chunk_headers"] is True
    assert not pipeline.active


def test_default_chat_uses_the_app_prompt_and_can_queue_an_ingestion(tmp_path):
    # core.answer.dispatch: a queued ingestion ends the turn with no second model call, and the trace holds no document text
    endpoint = FakeEndpoint()
    endpoint.chat_model.seen.clear()
    call = {"name": "ingest_data", "id": "c1", "args": {"source_type": "text", "source": "SECRET BODY", "name": "Note"}}
    endpoint.chat_model.replies[:] = [AIMessage("", tool_calls=[call])]
    calls = []
    tool = {"type": "function", "function": {"name": "ingest_data", "description": "d", "parameters": {"type": "object"}}}
    hooks = AppHooks(settings=settings, instructions=lambda *_: "OWNER PROMPT", tools=(tool,),
                     call_tool=lambda name, arguments: calls.append(name) or {"status": "queued", "job_id": 7, "name": "Note"})
    pipeline, *_ = make(tmp_path, endpoint, hooks=hooks)
    result = pipeline.run("Ingest this note", "", settings())
    assert result["answer"] == "Ingestion of Note is queued as job 7." and calls == ["ingest_data"] and result["units"] == []
    assert len(endpoint.chat_model.seen) == 1 and endpoint.chat_model.seen[-1][0].content == "OWNER PROMPT"
    assert "SECRET BODY" not in str(result["agent_trace"])


def test_default_chat_retries_once_when_the_model_returns_no_answer(tmp_path):
    endpoint = FakeEndpoint()
    endpoint.chat_model.replies[:] = [AIMessage(""), AIMessage("Final answer.")]
    pipeline, *_ = make(tmp_path, endpoint, hooks=AppHooks(settings=settings))
    result = pipeline.run("hi", "", settings())
    assert result["answer"] == "Final answer." and result["route"] == "direct_llm"
    assert any(event["type"] == "model.finalization_retry" for event in result["agent_trace"])


def post(port, origin):
    request = urllib.request.Request(f"http://127.0.0.1:{port}/api/pipeline", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json", "Origin": origin})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.headers.get("Access-Control-Allow-Origin")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Access-Control-Allow-Origin")


def test_pipeline_route_accepts_only_the_test_bench_origin(monkeypatch):
    # app.adopt contract: the browser sends the pipeline from the test bench origin; no other site can change it
    from http.server import ThreadingHTTPServer

    monkeypatch.setenv("BENCH_PORT", "8102")
    calls: list[dict] = []
    runtime = SimpleNamespace(log=lambda *a, **k: None, log_interaction=lambda *a, **k: None, record_timing=lambda *a, **k: None)
    app = SimpleNamespace(runtime=runtime, adopt_pipeline=lambda payload: calls.append(payload) or {"active": True})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_port
        assert post(port, "http://127.0.0.1:8102") == (200, "http://127.0.0.1:8102")
        assert post(port, "https://evil.example")[0] == 403 and len(calls) == 1
        preflight = urllib.request.Request(f"http://127.0.0.1:{port}/api/pipeline", method="OPTIONS", headers={"Origin": "https://evil.example"})
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(preflight, timeout=5)
    finally:
        server.shutdown()
    assert json.dumps(calls[0]) == "{}"


def test_llm_reranker_uses_the_reranker_settings():
    # rank.rerank LLM: the app settings set its temperature and output limit
    stages = retrieval_recipe({"reranker": "llm", "reranker_temperature": 0.3, "reranker_max_tokens": 900}, "balanced", "chat")["stages"]
    assert stages["rerankers"][0]["temperature"] == 0.3 and stages["rerankers"][0]["max_tokens"] == 900


def test_bm25_corpus_reloads_from_every_detail_store():
    # retrieve.search BM25: after a restart the corpus comes from the detail stores, not only Qdrant
    from storage import MetadataStore

    store = MetadataStore.__new__(MetadataStore)
    store._sql_detail_chunks = lambda: [{"unit_id": "s", "asset_id": "a", "title": "T", "content": "sql text"}]
    store._graph_detail_chunks = lambda: (_ for _ in ()).throw(RuntimeError("neo4j down"))
    store.detail_vectors = SimpleNamespace(payloads=lambda: [{"unit_id": "s", "content": "dup"}, {"unit_id": "v", "content": "vector text"}])
    chunks = {chunk["unit_id"]: chunk["content"] for chunk in store.detail_chunks()}
    assert chunks == {"s": "sql text", "v": "vector text"}


def test_app_chat_reports_a_failed_search_to_the_model(tmp_path):
    # core.answer.dispatch: in the RAG app a retrieval error goes back to the model as text
    endpoint = FakeEndpoint()
    endpoint.chat_model.replies[:] = [AIMessage("", tool_calls=[{"name": "retrieve_data", "id": "r1", "args": {"query": "port"}}]),
                                      AIMessage("The documents could not be searched.")]
    pipeline, *_ = make(tmp_path, endpoint, hooks=AppHooks(settings=settings))

    def broken(query, recipe):
        raise RuntimeError("Every selected retrieval branch failed")

    pipeline._retrieve_for_agent = broken
    result = pipeline.run("Which port?", "", settings())
    assert result["answer"] == "The documents could not be searched." and result["units"] == []
    assert any(event.get("status") == "error" for event in result["agent_trace"])


def test_busy_app_answers_409_and_bad_input_400():
    # Issue 3: a full queue or a reset during running jobs is a busy state, not bad input
    from http.server import ThreadingHTTPServer

    from application.jobs import Busy

    runtime = SimpleNamespace(log=lambda *a, **k: None, log_interaction=lambda *a, **k: None, record_timing=lambda *a, **k: None)

    def reset():
        raise Busy("Ingestion jobs are still running.")

    def queue(payload):
        raise ValueError("chunking_strategy is invalid.")

    app = SimpleNamespace(runtime=runtime, reset_all=reset, queue_ingest=queue)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        def send(path, body):
            request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", data=json.dumps(body).encode(),
                                             method="POST", headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=5) as response:
                    return response.status
            except urllib.error.HTTPError as exc:
                return exc.code
        assert send("/api/reset", {"confirm": True}) == 409
        assert send("/api/assets", {"chunking_strategy": "bad"}) == 400
    finally:
        server.shutdown()


def repair_app(assets, original=lambda asset_id: (b"hello", "text/markdown"), pending=False, queue=None):
    from application.service import NimbusApplication

    app = NimbusApplication.__new__(NimbusApplication)
    app.queued, app.logs, app.rechecks = [], [], []
    app.metadata_store = SimpleNamespace(asset=assets.get, original_for_asset=original)
    app.runtime = SimpleNamespace(log=lambda *a, **k: app.logs.append(a))
    app.pipeline = SimpleNamespace(status=lambda found: {"embedding_pending": pending})
    app.queue_ingest = queue or (lambda payload: app.queued.append(payload) or len(app.queued))
    app.rechecked = threading.Event()
    app.jobs = SimpleNamespace(job=lambda job_id: {"status": "complete"})
    app.integrity = SimpleNamespace(run=lambda notify=True: app.rechecks.append(notify) or app.rechecked.set())
    return app


def lost(*asset_ids, original_missing=()):
    from application.integrity import MANIFEST_MISSING, ORIGINAL_MISSING, IntegrityIssue, IntegrityReport

    issues = [IntegrityIssue(asset_id, "main", MANIFEST_MISSING) for asset_id in asset_ids]
    issues += [IntegrityIssue(asset_id, "main", ORIGINAL_MISSING) for asset_id in original_missing]
    return IntegrityReport("complete", 1.0, len(asset_ids), tuple(issues))


DOC = {"name": "doc.md", "chunking_strategy": "paragraph", "databases": ["sql"]}


def test_lost_manifest_is_queued_again_from_its_stored_original():
    # Issue 1: the job carries only the asset id; the check runs once more, without a second repair
    app = repair_app({"a1": DOC, "a2": DOC})
    assert app._repair_from_originals(lost("a1", "a2", original_missing=("a2",))) == [1]
    assert app.queued == [{"repair_asset_id": "a1", "name": "doc.md", "chunking_strategy": "paragraph", "databases": ["sql"]}]
    assert app.rechecked.wait(5) and app.rechecks == [False]


def test_repair_job_reads_the_original_when_it_runs_and_skips_a_deleted_asset():
    # Issue 1: an asset deleted while its repair waits is never brought back
    assets = {"a1": DOC}
    app = repair_app(assets)
    request = app._repair_payload({"repair_asset_id": "a1", "chunking_strategy": "paragraph", "databases": ["sql"]})
    assert request["file_data"] == "aGVsbG8=" and "repair_asset_id" not in request
    del assets["a1"]
    assert app._repair_payload({"repair_asset_id": "a1"}) is None
    result = app._ingest_job({"repair_asset_id": "a1", "name": "doc.md"}, 3)
    assert result["skipped"] and any(entry[2] == "repair_skipped" for entry in app.logs)


def test_repair_survives_one_failing_asset_and_still_rechecks():
    # Issue 1: an error for one asset is logged, the others are still repaired, and the re-check runs
    from application.jobs import Busy

    def queue(payload):
        if payload["repair_asset_id"] == "a1":
            raise Busy("The ingestion queue is full.")
        return 9

    app = repair_app({"a1": DOC, "a2": DOC}, queue=queue)
    assert app._repair_from_originals(lost("a1", "a2")) == [9]
    assert any(entry[2] == "repair_not_queued" for entry in app.logs) and app.rechecked.wait(5)


def test_repair_waits_while_an_adopted_embedding_waits_for_reindex():
    # Issue 1: a repair would mix two embedding models in one index, so it is deferred
    app = repair_app({"a1": DOC}, pending=True)
    assert app._repair_from_originals(lost("a1")) == [] and app.queued == []
    assert any(entry[2] == "repair_deferred" for entry in app.logs)


def test_job_queue_and_reset_answer_busy():
    # Issue 3: a full queue, a source already queued, and a reset during running jobs are busy states
    from application.jobs import Busy, JobQueue
    from application.service import NimbusApplication

    jobs = JobQueue.__new__(JobQueue)
    jobs._condition = threading.Condition()
    jobs._queued, jobs._max_queued, jobs._reserved_resources = 2, 2, {"repair:a1"}
    with pytest.raises(Busy, match="queue is full"):
        jobs.queue("ingest", "x", lambda *a: None, {})
    jobs._queued = 0
    with pytest.raises(Busy, match="already queued"):
        jobs.queue("ingest", "x", lambda *a: None, {}, resource_key="repair:a1")
    assert JobQueue.ingestion_resource_key({"repair_asset_id": "a1"}) == "repair:a1"
    app = NimbusApplication.__new__(NimbusApplication)
    app.jobs = SimpleNamespace(status=lambda: {"active": 1, "queued": 0})
    with pytest.raises(Busy, match="still running"):
        app.reset_all()


def test_qdrant_is_part_of_the_start_up_check(monkeypatch):
    # Issue 2: a service refuses to start when Qdrant is down, as for the other stores
    from storage.connections import DataServices

    services = DataServices.__new__(DataServices)
    services.qdrant_url = "http://qdrant.invalid"
    for name in ("_postgres_status", "_neo4j_status", "_minio_status"):
        monkeypatch.setattr(services, name, lambda: {"status": "ready"}, raising=False)
    replies = iter([503, 200])

    class Client:
        def __init__(self, **options):
            assert options["trust_env"] is False  # a proxy setting must not hide a local Qdrant

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, url):
            assert url == "http://qdrant.invalid/readyz"
            return SimpleNamespace(status_code=(code := next(replies)), is_success=code == 200)

    monkeypatch.setattr("storage.connections.httpx.Client", Client)
    with pytest.raises(RuntimeError, match="qdrant"):
        services.check()
    services.check()  # ready now
