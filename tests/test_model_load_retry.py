"""A model server that swaps models cancels loads; chat and structured calls retry like embeddings do."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

import config.retry as retry_module
import llm.client as client_module
from config import RetryBudget, is_model_load_cancellation, redact_credentials, retry_model_load
from connections import (
    ModelConnection,
    ModelConnections,
    ModelRef,
    SqliteConnectionStore,
    StructuredOutputFailed,
    StructuredOutputMethod,
    log_model_load_retry,
)
from connections.application import EndpointUnavailable, MethodRefused
from pipelines.agent import RecipeAgent
from pydantic import BaseModel

LOAD_ERROR = (
    "Error code: 400 - {'error': {'message': 'Failed to load model \"gemma-4-e4b-it\". "
    "Error: Engine protocol startup was aborted.'}}"
)


class ServerError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status


@pytest.fixture
def sleeps(monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(retry_module.time, "sleep", waited.append)
    return waited


class Answer(BaseModel):
    answer: str


# -- the policy ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["Startup was aborted", "Engine protocol aborted", LOAD_ERROR])
def test_the_new_markers_count_as_a_cancelled_load(text):
    assert is_model_load_cancellation(RuntimeError(text))


def test_the_budget_is_six_attempts_with_five_waits(sleeps):
    calls: list[int] = []

    def always() -> None:
        calls.append(1)
        raise ServerError(500, LOAD_ERROR)

    with pytest.raises(ServerError):
        retry_model_load(always)
    assert len(calls) == 6 and len(sleeps) == 5
    assert 20 < sum(sleeps) < 40


def test_a_404_never_retries_even_with_a_marker(sleeps):
    with pytest.raises(ServerError):
        retry_model_load(lambda: (_ for _ in ()).throw(ServerError(404, LOAD_ERROR)))
    assert sleeps == []


# -- structured calls ---------------------------------------------------------------------


class ScriptEndpoint:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.methods: list[StructuredOutputMethod] = []
        self.embeds = 0
        self.model = None

    def list_models(self, base_url, api_key):
        return []

    def structured(self, base_url, api_key, model, schema, method, messages, temperature, **options):
        self.methods.append(method)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def embed(self, base_url, api_key, model, texts):
        self.embeds += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def chat(self, base_url, api_key, model, temperature, **options):
        return self.model


def service(tmp_path, endpoint, on_retry=None) -> ModelConnections:
    return ModelConnections(
        SqliteConnectionStore(tmp_path / "c.sqlite"), endpoint, {}, lambda host: ["127.0.0.1"],
        ModelConnection("default", "http://127.0.0.1:1234/v1", "", StructuredOutputMethod.AUTO), on_retry=on_retry,
    )


def test_structured_retries_a_load_error_without_counting_a_refusal(tmp_path, sleeps):
    endpoint = ScriptEndpoint([EndpointUnavailable(LOAD_ERROR), EndpointUnavailable(LOAD_ERROR), Answer(answer="ok")])
    seen: list[tuple] = []
    connections = service(tmp_path, endpoint, lambda *args: seen.append(args))
    assert connections.structured(ModelRef("default", "m"), Answer, [("user", "hi")]) == Answer(answer="ok")
    assert len(set(endpoint.methods)) == 1 and len(endpoint.methods) == 3
    assert [item[:2] for item in seen] == [("structured", 1), ("structured", 2)]
    assert len(sleeps) == 2


def test_structured_still_falls_through_methods_on_a_real_refusal(tmp_path, sleeps):
    endpoint = ScriptEndpoint([MethodRefused("response_format"), EndpointUnavailable(LOAD_ERROR), Answer(answer="ok")])
    connections = service(tmp_path, endpoint)
    assert connections.structured(ModelRef("default", "m"), Answer, [("user", "hi")]).answer == "ok"
    assert len(set(endpoint.methods)) == 2 and len(sleeps) == 1


def test_structured_gives_up_after_six_attempts_and_not_on_a_404(tmp_path, sleeps):
    endpoint = ScriptEndpoint([EndpointUnavailable(LOAD_ERROR) for _ in range(6)])
    with pytest.raises(StructuredOutputFailed, match="Failed to load model"):
        service(tmp_path, endpoint).structured(ModelRef("default", "m"), Answer, [("user", "hi")])
    assert len(endpoint.methods) == 6 and len(sleeps) == 5
    sleeps.clear()
    endpoint = ScriptEndpoint([EndpointUnavailable("Error code: 404 - Failed to load model")])
    with pytest.raises(StructuredOutputFailed):
        service(tmp_path, endpoint).structured(ModelRef("default", "m"), Answer, [("user", "hi")])
    assert sleeps == []


def test_embed_reports_each_retry_through_on_retry_and_the_log_redacts(tmp_path, sleeps, caplog):
    secret = "user:" + "pass123"  # split so secret scanners skip this fake value
    endpoint = ScriptEndpoint([EndpointUnavailable(f"{LOAD_ERROR} at http://{secret}@host:1/v1"), [[1.0]]])
    seen: list[tuple] = []
    assert service(tmp_path, endpoint, lambda *args: seen.append(args)).embed(ModelRef("default", "e"), ["x"]) == [[1.0]]
    assert seen[0][0] == "embed" and seen[0][1] == 1 and isinstance(seen[0][3], EndpointUnavailable)
    with caplog.at_level(logging.WARNING):
        log_model_load_retry(*seen[0])
    assert "model_load_retry" in caplog.text and "operation=embed" in caplog.text and secret not in caplog.text


# -- the client chat call -----------------------------------------------------------------


class FlakyOpenAI:
    failures: list[Exception] = []
    calls = 0

    options: list[dict] = []

    def with_options(self, **options):
        FlakyOpenAI.options.append(options)
        return self

    def __init__(self, base_url, api_key, **_):
        def create(**kw):
            FlakyOpenAI.calls += 1
            if FlakyOpenAI.failures:
                raise FlakyOpenAI.failures.pop(0)
            message = SimpleNamespace(content="answer")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def test_the_client_chat_call_retries_and_reports_a_retry_event(sleeps, monkeypatch):
    monkeypatch.setattr(client_module, "OpenAI", FlakyOpenAI)
    FlakyOpenAI.calls = 0
    FlakyOpenAI.options = []
    FlakyOpenAI.failures = [ServerError(400, LOAD_ERROR), ServerError(500, LOAD_ERROR)]
    events: list[dict] = []
    client = client_module.OpenAICompatibleClient("http://h:1/v1", "k", "chat-m", "embed-m", event_sink=events.append)
    assert client.chat([{"role": "user", "content": "hi"}]) == "answer"
    assert FlakyOpenAI.calls == 3 and len(sleeps) == 2
    assert FlakyOpenAI.options and all(item == {"max_retries": 0} for item in FlakyOpenAI.options)
    assert [event["status"] for event in events].count("retry") == 2 and events[-1]["status"] == "success"


def test_the_client_chat_call_does_not_retry_a_404(sleeps, monkeypatch):
    monkeypatch.setattr(client_module, "OpenAI", FlakyOpenAI)
    FlakyOpenAI.calls = 0
    FlakyOpenAI.failures = [ServerError(404, LOAD_ERROR)]
    client = client_module.OpenAICompatibleClient("http://h:1/v1", "k", "chat-m", "embed-m")
    with pytest.raises(RuntimeError):
        client.chat([{"role": "user", "content": "hi"}])
    assert FlakyOpenAI.calls == 1 and sleeps == []


# -- the agent ----------------------------------------------------------------------------


class StreamingChat(BaseChatModel):
    """Each script entry is one call: a list of chunk texts, with an Exception item raised in place."""

    script: list = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "streaming-script"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        return self

    def _next(self) -> list:
        self.calls += 1
        return self.script.pop(0)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001
        text = ""
        for item in self._next():
            if isinstance(item, Exception):
                raise item
            text += item
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001
        for item in self._next():
            if isinstance(item, Exception):
                raise item
            yield ChatGenerationChunk(message=AIMessageChunk(content=item))


RECIPE = {"stages": {"policy": {"option": "model_decides"}, "mode": {"option": "fast"},
                     "answer": {"option": "model", "model": {"connection": "default", "model": "m"}}}}


def run_agent(tmp_path, chat: StreamingChat, events: list[dict] | None):
    endpoint = ScriptEndpoint([])
    endpoint.model = chat
    agent = RecipeAgent(service(tmp_path, endpoint), lambda query, recipe: {"sources": []})
    return agent.answer("q", RECIPE, emit=events.append if events is not None else None)


def test_the_agent_retries_a_failure_before_the_first_chunk(tmp_path, sleeps):
    chat = StreamingChat(script=[[ServerError(400, LOAD_ERROR)], ["Hel", "lo"]])
    events: list[dict] = []
    result = run_agent(tmp_path, chat, events)
    assert result["answer"] == "Hello" and chat.calls == 2 and len(sleeps) == 1
    assert "".join(event["delta"] for event in events if event["type"] == "assistant.delta") == "Hello"


def test_the_agent_never_retries_after_a_chunk_was_emitted(tmp_path, sleeps):
    chat = StreamingChat(script=[["Hel", ServerError(400, LOAD_ERROR)], ["Hel", "lo"]])
    events: list[dict] = []
    with pytest.raises(ServerError):
        run_agent(tmp_path, chat, events)
    assert chat.calls == 1 and sleeps == []
    assert [event["delta"] for event in events if event["type"] == "assistant.delta"] == ["Hel"]


def test_the_agent_retries_a_non_streaming_call(tmp_path, sleeps):
    chat = StreamingChat(script=[[ServerError(500, LOAD_ERROR)], ["Done"]])
    assert run_agent(tmp_path, chat, None)["answer"] == "Done"
    assert chat.calls == 2 and len(sleeps) == 1


def test_the_agent_does_not_retry_a_404(tmp_path, sleeps):
    chat = StreamingChat(script=[[ServerError(404, LOAD_ERROR)]])
    with pytest.raises(ServerError):
        run_agent(tmp_path, chat, [])
    assert chat.calls == 1 and sleeps == []


def test_a_model_unloaded_while_queued_is_retried():
    # Live LM Studio error (2026-12-03): the server unloads a model while a request for it waits in its queue
    from config.retry import is_model_load_cancellation

    class Bad(Exception):
        status_code = 400

    assert is_model_load_cancellation(Bad("Error code: 400 - {'error': 'Model was unloaded while the request was still in queue..'}"))


# -- permanent and transient failures, budgets, wiring --------------------------------------


@pytest.mark.parametrize("text", [
    "Error code: 400 - Failed to load model \"big\". Error: Insufficient resources to load the model",
    "Error code: 500 - engine protocol error: bad frame",
])
def test_a_permanent_load_failure_fails_fast(text, sleeps):
    assert not is_model_load_cancellation(ServerError(400, text))
    with pytest.raises(ServerError):
        retry_model_load(lambda: (_ for _ in ()).throw(ServerError(500, text)))
    assert sleeps == []


@pytest.mark.parametrize("error", [
    ServerError(408, "Request Timeout"), ServerError(429, "Too many requests"), ServerError(502, "bad gateway"),
    ServerError(503, "unavailable"), ServerError(504, "gateway timeout"), TimeoutError("read timed out"),
    EndpointUnavailable("Error code: 503 - busy"),
])
def test_a_transient_error_retries_three_attempts_with_two_waits(error, sleeps):
    calls: list[int] = []

    def always() -> None:
        calls.append(1)
        raise error

    with pytest.raises(type(error)):
        retry_model_load(always)
    assert len(calls) == 3 and len(sleeps) == 2 and sum(sleeps) < 5


def test_a_timeout_in_the_cause_chain_is_transient(sleeps):
    class APITimeoutError(Exception):
        pass

    def failing() -> None:
        raise EndpointUnavailable("Request timed out.") from APITimeoutError("Request timed out.")

    with pytest.raises(EndpointUnavailable):
        retry_model_load(failing)
    assert len(sleeps) == 2


def test_a_retry_budget_stops_the_retries_when_it_is_used_up(sleeps):
    budget = RetryBudget(2.0)
    calls: list[int] = []

    def always() -> None:
        calls.append(1)
        raise ServerError(500, LOAD_ERROR)

    with pytest.raises(ServerError):
        retry_model_load(always, budget=budget)
    assert len(calls) < 6 and sum(sleeps) <= 2.0


def test_the_agent_emits_model_retry_and_shares_one_turn_budget(tmp_path, sleeps, monkeypatch):
    import pipelines.agent as agent_module

    monkeypatch.setattr(agent_module, "TURN_RETRY_SECONDS", 1.0)
    chat = StreamingChat(script=[[ServerError(400, LOAD_ERROR)], [ServerError(400, LOAD_ERROR)], ["never"]])
    events: list[dict] = []
    endpoint = ScriptEndpoint([])
    endpoint.model = chat
    agent = RecipeAgent(service(tmp_path, endpoint), lambda query, recipe: {"sources": []})
    from pipelines.agent import AgentOptions

    with pytest.raises(ServerError):
        agent.answer("q", RECIPE, emit=events.append, options=AgentOptions())
    retries = [event for event in events if event["type"] == "model.retry"]
    assert len(retries) <= 1 and chat.calls <= 2
    chat = StreamingChat(script=[[ServerError(400, LOAD_ERROR)], ["ok"]])
    events.clear()
    monkeypatch.setattr(agent_module, "TURN_RETRY_SECONDS", 60.0)
    endpoint.model = chat
    agent.answer("q", RECIPE, emit=events.append, options=AgentOptions())
    assert [event["attempt"] for event in events if event["type"] == "model.retry"] == [1]


def test_probe_retries_a_load_error(tmp_path, sleeps):
    endpoint = ScriptEndpoint([EndpointUnavailable(LOAD_ERROR), Answer(answer="ready")])
    connections = service(tmp_path, endpoint)
    connection = connections._connection("default")
    assert connections._probe_method(connection, "k", "m") in StructuredOutputMethod
    assert len(sleeps) == 1


def test_a_load_error_with_a_refusal_word_is_never_a_method_refusal(monkeypatch):
    import openai
    import httpx
    from connections import OpenAICompatibleEndpoint

    response = httpx.Response(400, request=httpx.Request("POST", "http://h/v1"))
    error = openai.BadRequestError(LOAD_ERROR + " tools response_format", response=response, body=None)

    class Runnable:
        def invoke(self, prompt):
            raise error

    class Chat:
        def __init__(self, **kw):
            pass

        def with_structured_output(self, *a, **kw):
            return Runnable()

    monkeypatch.setattr("connections.infrastructure.ChatOpenAI", Chat)
    with pytest.raises(EndpointUnavailable):
        OpenAICompatibleEndpoint().structured("http://h/v1", "k", "m", Answer, StructuredOutputMethod.JSON_SCHEMA, [("user", "x")], 0.0)


def test_the_chat_endpoint_client_has_sdk_retries_off():
    from connections import OpenAICompatibleEndpoint

    assert OpenAICompatibleEndpoint().chat("http://h/v1", "k", "m", 0.0).max_retries == 0


def test_a_backoff_wait_gives_the_embedding_slot_back(sleeps, monkeypatch):
    client = client_module.OpenAICompatibleClient("http://h:1/v1", "k", "chat-m", "embed-m")
    client.configure_embeddings(concurrency=1, batch_size=8)
    seen: list[int] = []
    monkeypatch.setattr(retry_module.time, "sleep", lambda delay: seen.append(client.embedding_status()["active_requests"]))
    with client._embedding_slot():
        assert client.embedding_status()["active_requests"] == 1
        client._sleep_without_slot(1.0)
        assert client.embedding_status()["active_requests"] == 1
    assert seen == [0] and client.embedding_status()["active_requests"] == 0


def test_credentials_tokens_and_keys_are_masked():
    text = redact_credentials("Authorization: Bearer abc.def-123 and key sk-live-999 at http://u:p@h/x")
    assert "abc.def-123" not in text and "sk-live-999" not in text and "u:p@" not in text


def test_streamed_chat_asks_the_server_for_token_usage():
    # Live 2026-12-04: a streamed chat turn reported no tokens until stream usage was requested
    from connections.infrastructure import OpenAICompatibleEndpoint

    assert OpenAICompatibleEndpoint().chat("http://h/v1", "k", "m", 0.0).stream_usage is True
