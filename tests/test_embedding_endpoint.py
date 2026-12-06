"""Issue 14: embeddings can go to a second server; chat never does."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest

import config.retry as retry_module
import llm.client as client_module
from application.observability import ObservabilityUseCases
from config import LOCAL_KEY, EmbeddingEndpoint, embedding_endpoint, endpoint_host, redact_credentials
from connections import ModelConnection, ModelConnections, ModelRef, SqliteConnectionStore, StructuredOutputMethod
from connections.application import EndpointUnavailable

CHAT = "http://chat-host:1234/v1"
EMBED = "http://embed-host:11434/v1"
CHAT_KEY = "chat-secret-key"
EMBED_KEY = "embed-secret-key"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "EMBEDDING_BASE_URL", "EMBEDDING_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def configure(monkeypatch, **values):
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def test_resolution_without_the_variables_uses_the_chat_endpoint(monkeypatch):
    configure(monkeypatch, OPENAI_BASE_URL=CHAT + "/", OPENAI_API_KEY=CHAT_KEY)
    assert embedding_endpoint() == (CHAT, CHAT_KEY)
    configure(monkeypatch, EMBEDDING_BASE_URL="")
    assert embedding_endpoint()[0] == CHAT


def test_resolution_with_the_variables_uses_the_second_endpoint_and_its_own_key(monkeypatch):
    configure(monkeypatch, OPENAI_BASE_URL=CHAT, OPENAI_API_KEY=CHAT_KEY, EMBEDDING_BASE_URL=EMBED + "/", EMBEDDING_API_KEY=EMBED_KEY)
    assert embedding_endpoint() == (EMBED, EMBED_KEY)


def test_the_chat_key_is_never_sent_to_the_second_endpoint(monkeypatch):
    configure(monkeypatch, OPENAI_BASE_URL=CHAT, OPENAI_API_KEY=CHAT_KEY, EMBEDDING_BASE_URL=EMBED)
    url, key = embedding_endpoint()
    assert url == EMBED and key == LOCAL_KEY


class FakeOpenAI:
    instances: list["FakeOpenAI"] = []

    def __init__(self, base_url, api_key, **_):
        self.base_url, self.api_key = base_url, api_key
        self.calls: list[str] = []
        FakeOpenAI.instances.append(self)
        outer = self
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: outer._chat()))
        self.embeddings = SimpleNamespace(create=lambda **kw: outer._embed(kw))

    def _chat(self):
        self.calls.append("chat")
        message = SimpleNamespace(content="answer")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    def _embed(self, kw):
        self.calls.append("embed")
        count = len(kw["input"]) if isinstance(kw["input"], list) else 1
        data = [SimpleNamespace(index=i, embedding=[1.0, 0.0]) for i in range(count)]
        return SimpleNamespace(data=data, usage=None)


def build_client(embedding_url="", embedding_key="", events=None):
    FakeOpenAI.instances = []
    return client_module.OpenAICompatibleClient(
        CHAT, CHAT_KEY, "chat-m", "embed-m", event_sink=events.append if events is not None else None,
        embedding_base_url=embedding_url, embedding_api_key=embedding_key,
    )


def test_chat_never_uses_the_embedding_endpoint_and_embeddings_do(monkeypatch):
    monkeypatch.setattr(client_module, "OpenAI", FakeOpenAI)
    client = build_client(EMBED, EMBED_KEY)
    client.chat([{"role": "user", "content": "hi"}])
    client.embed_text("one")
    client.embed_texts(["a", "b"])
    by_url = {item.base_url: item for item in FakeOpenAI.instances}
    assert by_url[CHAT].calls == ["chat"]
    assert by_url[EMBED].calls == ["embed", "embed"]
    assert by_url[CHAT].api_key == CHAT_KEY and by_url[EMBED].api_key == EMBED_KEY


def test_without_a_second_endpoint_one_server_does_both(monkeypatch):
    monkeypatch.setattr(client_module, "OpenAI", FakeOpenAI)
    client = build_client()
    client.chat([{"role": "user", "content": "hi"}])
    client.embed_text("one")
    assert len(FakeOpenAI.instances) == 1 and FakeOpenAI.instances[0].calls == ["chat", "embed"]
    assert client.embedding_base_url == CHAT


def test_the_embedding_key_is_not_logged_or_returned(monkeypatch, caplog):
    monkeypatch.setattr(client_module, "OpenAI", FakeOpenAI)
    events: list[dict] = []
    with caplog.at_level(logging.DEBUG):
        client = build_client(EMBED, EMBED_KEY, events)
        client.embed_text("one")
        client.embed_texts(["a", "b"])
    assert EMBED_KEY not in caplog.text
    assert EMBED_KEY not in json.dumps(events, default=str)
    assert EMBED_KEY not in json.dumps(client.cache_stats()) + json.dumps(client.embedding_status())


def test_endpoint_host_drops_scheme_path_credentials_and_query():
    assert endpoint_host("https://user:pw@embed-host:11434/v1?key=abc") == "embed-host:11434"
    assert endpoint_host("") == ""


def test_health_shows_hosts_only(monkeypatch):
    monkeypatch.setattr(client_module, "OpenAI", FakeOpenAI)
    client = build_client("http://user:%s@embed-host:11434/v1" % EMBED_KEY, EMBED_KEY)
    app = SimpleNamespace(
        metadata_store=SimpleNamespace(
            assets=lambda: [], metadata_vectors=SimpleNamespace(status=lambda: {}),
            detail_vectors=SimpleNamespace(status=lambda: {}),
        ),
        runtime=SimpleNamespace(sessions=lambda: []), llm=client, mcp_url="",
        services=SimpleNamespace(status=lambda: {}), metadata_embedder=SimpleNamespace(status=lambda: {}),
        jobs=SimpleNamespace(status=lambda: {}),
        integrity=SimpleNamespace(report=SimpleNamespace(to_dict=lambda: {})),
    )
    health = ObservabilityUseCases.health(app)
    assert health["endpoints"] == {"chat": "chat-host:1234", "embedding": "embed-host:11434"}
    assert EMBED_KEY not in json.dumps(health) and CHAT_KEY not in json.dumps(health)


class RecordingEndpoint:
    def __init__(self):
        self.embeds: list[tuple[str, str]] = []

    def embed(self, base_url, api_key, model, texts):
        self.embeds.append((base_url, api_key))
        return [[1.0] for _ in texts]


def connections(tmp_path, embedding_default):
    endpoint = RecordingEndpoint()
    default = ModelConnection("default", CHAT, "OPENAI_API_KEY", StructuredOutputMethod.AUTO)
    service = ModelConnections(
        SqliteConnectionStore(tmp_path / "c.sqlite"), endpoint, {"OPENAI_API_KEY": CHAT_KEY}, lambda host: ["93.184.216.34"],
        default, embedding_default=embedding_default,
    )
    return service, endpoint


def test_default_connection_embeddings_follow_the_embedding_endpoint(tmp_path):
    service, endpoint = connections(tmp_path, EmbeddingEndpoint(EMBED, EMBED_KEY))
    service.embed(ModelRef("default", "embed-m"), ["x"])
    assert endpoint.embeds == [(EMBED, EMBED_KEY)]
    assert service.listing()[0]["base_url"] == CHAT
    assert service.listing()[0]["embedding_host"] == "embed-host:11434"
    assert EMBED_KEY not in json.dumps(service.listing())


def test_default_connection_embeddings_stay_on_the_chat_server_when_unset(tmp_path):
    service, endpoint = connections(tmp_path, EmbeddingEndpoint(CHAT, CHAT_KEY))
    service.embed(ModelRef("default", "embed-m"), ["x"])
    assert endpoint.embeds == [(CHAT, CHAT_KEY)]


# Retry of a model-load cancellation.


class CancelOpenAI(FakeOpenAI):
    failures: list[Exception] = []

    def _embed(self, kw):
        if CancelOpenAI.failures:
            self.calls.append("embed-failed")
            raise CancelOpenAI.failures.pop(0)
        return super()._embed(kw)


class ServerError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status_code = status


CANCELED = 'Error code: 400 - Failed to load model "embed-m". Error: Operation canceled.'


@pytest.fixture
def sleeps(monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(retry_module.time, "sleep", waited.append)
    monkeypatch.setattr(client_module, "OpenAI", CancelOpenAI)
    return waited


def test_a_cancellation_then_success_returns_vectors_after_one_retry(sleeps):
    CancelOpenAI.failures = [ServerError(400, CANCELED)]
    events: list[dict] = []
    client = build_client(events=events)
    vectors = client.embed_texts(["a", "b"])
    assert len(vectors) == 2
    assert len(sleeps) == 1 and 0.7 <= sleeps[0] <= 1.3
    retries = [event for event in events if event["status"] == "retry"]
    assert len(retries) == 1 and retries[0]["attempt"] == 1


def test_a_single_text_and_a_server_error_retry_too(sleeps):
    CancelOpenAI.failures = [ServerError(503, "Operation canceled"), ServerError(500, "Failed to load model x: startup was aborted")]
    assert len(build_client().embed_text("one")) == 2
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0] * 1.2


def test_six_cancellations_raise_the_original_error(sleeps):
    CancelOpenAI.failures = [ServerError(400, CANCELED) for _ in range(6)]
    with pytest.raises(RuntimeError, match="Operation canceled"):
        build_client().embed_texts(["a"])
    assert len(sleeps) == 5


def test_a_model_not_found_error_does_not_retry(sleeps):
    CancelOpenAI.failures = [ServerError(400, "Error code: 400 - model 'nope' not found")]
    with pytest.raises(RuntimeError, match="not found"):
        build_client().embed_texts(["a"])
    assert sleeps == []


def test_other_client_errors_do_not_retry_even_with_a_marker(sleeps):
    CancelOpenAI.failures = [ServerError(404, CANCELED)]
    with pytest.raises(RuntimeError):
        build_client().embed_texts(["a"])
    assert sleeps == []


def test_connection_embeddings_retry_a_cancellation_and_not_a_wrong_model(tmp_path, monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(retry_module.time, "sleep", waited.append)
    service, endpoint = connections(tmp_path, None)
    original = endpoint.embed
    outcomes = [EndpointUnavailable(CANCELED)]

    def flaky(*args):
        if outcomes:
            raise outcomes.pop(0)
        return original(*args)

    endpoint.embed = flaky
    assert service.embed(ModelRef("default", "embed-m"), ["x"]) == [[1.0]]
    assert len(waited) == 1
    outcomes.append(EndpointUnavailable("Error code: 400 - model not found"))
    with pytest.raises(Exception, match="not found"):
        service.embed(ModelRef("default", "nope"), ["x"])
    assert len(waited) == 1


def test_warning_when_the_embedding_key_is_ignored(monkeypatch, caplog):
    configure(monkeypatch, OPENAI_BASE_URL=CHAT, EMBEDDING_BASE_URL=" " + CHAT + " ", EMBEDDING_API_KEY=EMBED_KEY)
    with caplog.at_level(logging.WARNING):
        assert embedding_endpoint() == (CHAT, LOCAL_KEY)
    assert "EMBEDDING_API_KEY is ignored" in caplog.text and EMBED_KEY not in caplog.text


def test_a_connection_reset_is_retried(sleeps):
    CancelOpenAI.failures = [ConnectionResetError("Connection reset by peer")]
    assert len(build_client().embed_text("one")) == 2
    assert len(sleeps) == 1


def test_connection_path_never_retries_a_404_with_a_marker(tmp_path, monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(retry_module.time, "sleep", waited.append)
    service, endpoint = connections(tmp_path, None)

    def refuse(*args):
        try:
            raise ServerError(404, CANCELED)
        except ServerError as cause:
            raise EndpointUnavailable("Error code: 404") from cause

    endpoint.embed = refuse
    with pytest.raises(Exception, match="404"):
        service.embed(ModelRef("default", "embed-m"), ["x"])
    assert waited == []


def test_credentials_in_a_url_never_reach_errors_or_events(sleeps):
    secret_url = "http://user:pass@embed-host:11434/v1"
    leaking = f"Error code: 400 - Failed to load model (operation canceled) at {secret_url} key={EMBED_KEY}"
    CancelOpenAI.failures = [ServerError(400, leaking) for _ in range(6)]
    events: list[dict] = []
    client = build_client(secret_url, EMBED_KEY, events)
    with pytest.raises(RuntimeError) as raised:
        client.embed_texts(["a"])
    everything = str(raised.value) + json.dumps(events, default=str)
    assert "user:pass@" not in everything
    assert any(event["status"] == "retry" for event in events)
    assert "embed-host:11434" in str(raised.value)
    assert redact_credentials("see https://u:p@h/x and http://h2/y") == "see https://h/x and http://h2/y"


def test_the_sdk_does_not_retry_embeddings_on_its_own(monkeypatch):
    seen: dict = {}

    class Recording(FakeOpenAI):
        def with_options(self, **options):
            seen.update(options)
            return self

    monkeypatch.setattr(client_module, "OpenAI", Recording)
    build_client(EMBED, EMBED_KEY).embed_text("one")
    assert seen == {"max_retries": 0}


# Wiring: each entry point sends embeddings to EMBEDDING_BASE_URL and chat to OPENAI_BASE_URL.


class Quiet:
    """A stand-in for a heavy collaborator: accepts any call and any attribute."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def __getattr__(self, name):
        return Quiet()

    def __len__(self):
        return 0

    def __iter__(self):
        return iter(())

    def __call__(self, *args, **kwargs):
        return Quiet()

    @classmethod
    def evaluation(cls):
        return cls()


@pytest.fixture
def wired_environment(monkeypatch):
    monkeypatch.setattr(client_module, "OpenAI", FakeOpenAI)
    FakeOpenAI.instances = []
    configure(
        monkeypatch, OPENAI_BASE_URL=CHAT, OPENAI_API_KEY=CHAT_KEY, OPENAI_MODEL="chat-m", EMBEDDING_MODEL="embed-m",
        EMBEDDING_BASE_URL=EMBED, EMBEDDING_API_KEY=EMBED_KEY,
    )


def assert_client_split(llm):
    llm.embed_text("x")
    llm.chat([{"role": "user", "content": "hi"}])
    by_url = {item.base_url: item for item in FakeOpenAI.instances}
    assert by_url[EMBED].calls == ["embed"] and by_url[CHAT].calls == ["chat"]


def test_bench_plane_sends_embeddings_to_the_embedding_endpoint(wired_environment, tmp_path, monkeypatch):
    import testbench.plane as plane

    for name in ("RuntimeStore", "DataServices", "FileStore", "MetadataStore", "IngestionPipeline", "MetadataFirstRetriever"):
        monkeypatch.setattr(plane, name, Quiet)
    (tmp_path / "data").mkdir()
    built = plane.BenchPlane(tmp_path, Quiet())
    assert_client_split(built.llm)


def test_app_service_sends_embeddings_to_the_embedding_endpoint(wired_environment, tmp_path, monkeypatch):
    import application.service as service

    for name in (
        "RuntimeStore", "DataServices", "FileStore", "MetadataStore", "IngestionPipeline", "MetadataFirstRetriever",
        "NimbusMCPServer", "JobQueue", "PromptRepository", "AdoptedPipeline", "PipelineStore", "AppHooks",
        "SqliteConnectionStore", "AssetIntegrityChecker", "IntegrityPlane",
    ):
        if hasattr(service, name):
            monkeypatch.setattr(service, name, Quiet)
    captured: list = []

    def connections_factory(*args, **kwargs):
        captured.append(kwargs)
        return Quiet()

    monkeypatch.setattr(service, "ModelConnections", connections_factory)
    monkeypatch.setattr(service.NimbusApplication, "_apply_runtime_settings", lambda self, settings: None, raising=False)
    monkeypatch.setattr(service.NimbusApplication, "_chat_tools", lambda self: [], raising=False)
    app = service.NimbusApplication(tmp_path)
    assert_client_split(app.llm)
    assert captured and captured[0]["embedding_default"] == EmbeddingEndpoint(EMBED, EMBED_KEY)


def test_test_bench_default_connection_sends_embeddings_to_the_embedding_endpoint(wired_environment, tmp_path, monkeypatch):
    import testbench as bench

    for name in ("BenchPlane", "Recipes", "RecipeStore", "TestbenchStore", "Bm25Index", "Datasets", "RecipeIngestion",
                 "RecipeRetrieval", "FlashRankReranker", "ApiReranker", "RecipeAgent", "Experiments", "Sweeps",
                 "SqliteConnectionStore", "resolve_evaluation_dataset_root", "PromptRepository"):
        if hasattr(bench, name):
            monkeypatch.setattr(bench, name, Quiet)
    captured: list = []

    def connections_factory(*args, **kwargs):
        captured.append(kwargs)
        return Quiet()

    monkeypatch.setattr(bench, "ModelConnections", connections_factory)
    bench.Testbench(tmp_path)
    assert captured and captured[0]["embedding_default"] == EmbeddingEndpoint(EMBED, EMBED_KEY)
