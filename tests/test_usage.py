"""Contract tests of Issue #12: token usage, cost, and prompt versions for model calls.

Fakes stand only at the outside edges: the model endpoint (an OpenAI-compatible server) and the
storage services. SQLite stores are real files in tmp_path.
"""

from __future__ import annotations

import base64
import hashlib
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult, LLMResult

import llm.client as client_module
from application.adopted import AppHooks, _ModelCallLog
from application.chat import ChatUseCases
from connections import (
    ConnectionRefused,
    ModelConnection,
    ModelConnections,
    SqliteConnectionStore,
    StructuredOutputMethod,
)
from pipelines.agent import RecipeAgent
from pipelines.rerankers import Bm25Index
from recipes import Recipes, RecipeStore
from storage import RuntimeStore
from testbench.datasets import Datasets
from testbench.experiments import ExperimentRefused, Experiments, build_report
from testbench.store import TestbenchStore
from tests.test_adopted_pipeline import make as make_pipeline
from tests.test_adopted_pipeline import settings as app_settings
from tests.test_testbench import ROOT, FakeEndpoint, StubIngestion, StubRetrieval

GEMMA = {"connection": "default", "model": "gemma"}
LOCAL = "http://127.0.0.1:1234/v1"


def usage_module():
    """The module the design names. Imported per test, so each test fails on its own while it is missing."""
    import llm.usage as module

    return module


def priced(input_price=None, output_price=None, name="default", base_url=LOCAL) -> ModelConnection:
    return ModelConnection(name, base_url, "", StructuredOutputMethod.AUTO,
                           price_input_per_million=input_price, price_output_per_million=output_price)


def reply(text: str, tokens: tuple[int, int] | None = None, **fields) -> AIMessage:
    if tokens is None:
        return AIMessage(text, **fields)
    return AIMessage(text, usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1],
                                           "total_tokens": tokens[0] + tokens[1]}, **fields)


def tool_call(tokens=None) -> AIMessage:
    return reply("", tokens, tool_calls=[{"name": "retrieve_data", "args": {"query": "port"}, "id": "c1"}])


# -- prompt version ----------------------------------------------------------------------


def test_prompt_version_is_the_first_12_hex_of_the_sha256_of_the_exact_text():
    usage = usage_module()
    text = "You answer from the sources only.\n"
    assert usage.prompt_version(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def test_prompt_version_changes_when_one_character_of_the_prompt_changes():
    # An edited prompt must never share a version with the old one, even for whitespace only.
    usage = usage_module()
    assert usage.prompt_version("Cite each fact.") != usage.prompt_version("Cite each fact. ")
    assert usage.prompt_version("Cite each fact.") == usage.prompt_version("Cite each fact.")


def _graph_call(log: _ModelCallLog, messages, message: AIMessage) -> None:
    log.on_chat_model_start({}, [messages], run_id="run-1")
    log.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id="run-1")


def test_graph_model_call_log_carries_the_system_prompt_version_and_not_the_prompt():
    usage = usage_module()
    events: list[dict] = []
    _graph_call(_ModelCallLog(events.append, "chat-m"),
                [SystemMessage("SYSTEM PROMPT TEXT"), HumanMessage("user question")], reply("ok", (3, 1)))
    assert events[0]["prompt_version"] == usage.prompt_version("SYSTEM PROMPT TEXT")
    assert "SYSTEM PROMPT TEXT" not in str(events[0]), "the log must keep the hash, never the prompt"


def test_graph_model_call_log_versions_the_first_message_when_there_is_no_system_message():
    usage = usage_module()
    events: list[dict] = []
    _graph_call(_ModelCallLog(events.append, "chat-m"), [HumanMessage("first message"), HumanMessage("second")], reply("ok"))
    assert events[0]["prompt_version"] == usage.prompt_version("first message")


def test_chat_turn_logs_the_version_of_the_system_prompt_the_model_actually_saw(tmp_path):
    usage = usage_module()
    endpoint = FakeEndpoint()
    endpoint.chat_model.seen.clear()
    endpoint.chat_model.replies[:] = [reply("Port 7443 [1].", (5, 2))]
    events: list[dict] = []
    pipeline, *_ = make_pipeline(tmp_path, endpoint, hooks=AppHooks(settings=app_settings, model_event=events.append))
    pipeline.run("Which port?", "", app_settings())
    system_text = str(endpoint.chat_model.seen[0][0].content)
    assert events and all(event["prompt_version"] == usage.prompt_version(system_text) for event in events)


class _OpenAIWithUsage:
    def with_options(self, **options):
        return self

    def __init__(self, base_url, api_key, **_):
        def create(**kw):
            message = SimpleNamespace(content="answer")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                                   usage=SimpleNamespace(prompt_tokens=11, completion_tokens=4, total_tokens=15))

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


@pytest.mark.parametrize("messages, versioned", [
    ([{"role": "system", "content": "CLIENT SYSTEM"}, {"role": "user", "content": "hi"}], "CLIENT SYSTEM"),
    ([{"role": "user", "content": "only user"}], "only user"),
])
def test_client_chat_event_carries_the_prompt_version(monkeypatch, messages, versioned):
    usage = usage_module()
    monkeypatch.setattr(client_module, "OpenAI", _OpenAIWithUsage)
    events: list[dict] = []
    client = client_module.OpenAICompatibleClient("http://h:1/v1", "k", "chat-m", "embed-m", event_sink=events.append)
    client.chat(messages)
    done = [event for event in events if event["operation"] == "chat_completion"]
    assert done and done[-1]["prompt_version"] == usage.prompt_version(versioned)


# -- token usage -------------------------------------------------------------------------


def test_usage_sums_input_and_output_tokens_separately():
    usage = usage_module()
    total = usage.Usage(10, 2) + usage.Usage(5, 3)
    assert (total.input_tokens, total.output_tokens, total.known) == (15, 5, True)


def test_usage_reads_langchain_usage_metadata():
    usage = usage_module()
    found = usage.usage_from(reply("x", (120, 30)))
    assert (found.input_tokens, found.output_tokens, found.known) == (120, 30, True)


def test_usage_reads_openai_prompt_and_completion_tokens():
    usage = usage_module()
    response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=42, completion_tokens=8, total_tokens=50))
    found = usage.usage_from(response)
    assert (found.input_tokens, found.output_tokens, found.known) == (42, 8, True)


@pytest.mark.parametrize("value", [AIMessage("no usage"), SimpleNamespace(usage=None), object(), None])
def test_missing_usage_gives_zeros_marked_unknown_and_never_raises(value):
    usage = usage_module()
    found = usage.usage_from(value)
    assert (found.input_tokens, found.output_tokens, found.known) == (0, 0, False)


def test_a_sum_with_one_unknown_call_is_unknown():
    # A turn total must not claim to be exact when one call reported nothing.
    usage = usage_module()
    total = usage.usage_from(reply("x", (7, 3))) + usage.usage_from(AIMessage("none"))
    assert (total.input_tokens, total.output_tokens, total.known) == (7, 3, False)


# -- chat turn usage ---------------------------------------------------------------------


def test_chat_turn_usage_sums_every_model_call_of_the_turn(tmp_path):
    endpoint = FakeEndpoint()
    endpoint.chat_model.replies[:] = [tool_call((100, 10)), reply("Port 7443 [1].", (300, 40))]
    pipeline, *_ = make_pipeline(tmp_path, endpoint, hooks=AppHooks(settings=app_settings))
    result = pipeline.run("Which port?", "", app_settings(default_mode="balanced"))
    assert result["usage"] == {"input_tokens": 400, "output_tokens": 50, "known": True}


def test_streamed_chat_turn_still_counts_the_tokens(tmp_path):
    # The streaming path rebuilds each reply; the usage must survive that.
    endpoint = FakeEndpoint()
    endpoint.chat_model.replies[:] = [reply("Port 7443 [1].", (80, 20))]
    pipeline, *_ = make_pipeline(tmp_path, endpoint, hooks=AppHooks(settings=app_settings))
    events: list[dict] = []
    result = pipeline.run("Which port?", "", app_settings(), event_sink=events.append)
    assert result["usage"] == {"input_tokens": 80, "output_tokens": 20, "known": True}


def test_chat_turn_without_reported_usage_is_marked_unknown_not_zero_cost(tmp_path):
    endpoint = FakeEndpoint()
    endpoint.chat_model.replies[:] = [reply("Port 7443 [1].")]
    pipeline, *_ = make_pipeline(tmp_path, endpoint, hooks=AppHooks(settings=app_settings))
    result = pipeline.run("Which port?", "", app_settings())
    assert result["usage"] == {"input_tokens": 0, "output_tokens": 0, "known": False}


def test_chat_api_response_and_stored_assistant_message_keep_the_turn_usage(tmp_path):
    endpoint = FakeEndpoint()
    endpoint.chat_model.replies[:] = [reply("Port 7443 [1].", (60, 9))]
    pipeline, *_ = make_pipeline(tmp_path, endpoint, hooks=AppHooks(settings=app_settings))
    chat = object.__new__(ChatUseCases)
    chat.runtime = RuntimeStore(tmp_path / "app.sqlite")
    chat.pipeline = pipeline
    session = chat.runtime.create_session()
    response = chat.chat(session["id"], "Which port?")
    wanted = {"input_tokens": 60, "output_tokens": 9, "known": True}
    assert response["usage"] == wanted
    stored = [message for message in chat.runtime.messages(session["id"]) if message["role"] == "assistant"]
    assert stored[-1]["metadata"]["usage"] == wanted


# -- price and cost ----------------------------------------------------------------------


def connections_service(tmp_path, endpoint=None) -> ModelConnections:
    return ModelConnections(SqliteConnectionStore(tmp_path / "c.sqlite"), endpoint or FakeEndpoint(), {"HOSTED_KEY": "sk-x"},
                            lambda host: ["93.184.216.34"], priced())


def hosted(**prices) -> dict:
    return {"name": "hosted", "base_url": "https://api.example.com/v1", "api_key_env": "HOSTED_KEY",
            "structured_output": "auto", "test_model": "chat-a", **prices}


def test_connection_price_is_saved_and_listed(tmp_path):
    service = connections_service(tmp_path)
    added = service.add(hosted(price_input_per_million=0.5, price_output_per_million=1.5))
    assert (added["price_input_per_million"], added["price_output_per_million"]) == (0.5, 1.5)
    reopened = connections_service(tmp_path)  # a restart reads the price back from SQLite
    row = next(item for item in reopened.listing() if item["name"] == "hosted")
    assert (row["price_input_per_million"], row["price_output_per_million"]) == (0.5, 1.5)


def test_connection_without_a_price_lists_no_price(tmp_path):
    service = connections_service(tmp_path)
    service.add(hosted())
    row = next(item for item in service.listing() if item["name"] == "hosted")
    assert row["price_input_per_million"] is None and row["price_output_per_million"] is None


@pytest.mark.parametrize("field, value", [("price_input_per_million", -0.01), ("price_output_per_million", -1),
                                          ("price_input_per_million", "cheap")])
def test_connection_refuses_a_negative_or_non_number_price_and_saves_nothing(tmp_path, field, value):
    service = connections_service(tmp_path)
    with pytest.raises(ConnectionRefused):
        service.add(hosted(**{field: value}))
    assert all(item["name"] != "hosted" for item in service.listing())


def test_existing_connection_table_without_price_columns_still_opens_and_keeps_prices(tmp_path):
    # A database from before this change has no price columns.
    path = tmp_path / "c.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE model_connections (name TEXT PRIMARY KEY, base_url TEXT NOT NULL, api_key_env TEXT NOT NULL,
                      structured_output TEXT NOT NULL, working_method TEXT, models_json TEXT NOT NULL DEFAULT '[]')""")
        db.execute("INSERT INTO model_connections VALUES ('old', 'https://old.example.com/v1', '', 'auto', NULL, '[]')")
    store = SqliteConnectionStore(path)
    assert store.get("old").price_input_per_million is None
    store.save(priced(2.0, 8.0, name="hosted", base_url="https://api.example.com/v1"))
    saved = store.get("hosted")
    assert (saved.price_input_per_million, saved.price_output_per_million) == (2.0, 8.0)


def test_cost_multiplies_tokens_by_the_price_per_million():
    usage = usage_module()
    value = usage.cost(usage.Usage(1_000_000, 500_000), priced(2.0, 8.0))
    assert value == pytest.approx(6.0)


def test_cost_is_none_for_an_unpriced_connection_not_zero():
    usage = usage_module()
    assert usage.cost(usage.Usage(1000, 1000), priced()) is None


def test_cost_of_zero_tokens_on_a_priced_connection_is_zero():
    usage = usage_module()
    assert usage.cost(usage.Usage(0, 0), priced(2.0, 8.0)) == 0.0


# -- experiments: tokens, cost, budget ---------------------------------------------------


class UsageChat(BaseChatModel):
    """An answer model whose every reply reports the same token counts, or none."""

    tokens: tuple[int, int] | None = (1_000_000, 0)
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "usage"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=reply("Port 9000 [1].", self.tokens))])


def _questions(count: int) -> list[dict]:
    return [{"id": f"q{n}", "name": f"Port {n}", "question": f"Which port, {n}?", "expected_sources": ["ops"],
             "required_terms": ["9000"], "possible_answers": ["9000"]} for n in range(1, count + 1)]


def answer_experiments(tmp_path: Path, default: ModelConnection, tokens=(1_000_000, 0), questions=4):
    endpoint = FakeEndpoint()
    endpoint.chat_model = UsageChat(tokens=tokens)
    endpoint.answers["_WarmUp"] = {"ready": True}  # the experiment warms each model with one structured call
    connections = ModelConnections(SqliteConnectionStore(tmp_path / "c.sqlite"), endpoint, {}, lambda host: ["127.0.0.1"], default)
    recipes = Recipes(RecipeStore(tmp_path / "r.sqlite"), connections.models, connections.listing)
    store = TestbenchStore(tmp_path / "tb.sqlite")
    datasets = Datasets(store, ROOT / "eval_data", tmp_path / "owner", connections)
    text = "The relay listens on port 9000."
    dataset = datasets.add({"name": "Ops", "questions": _questions(questions),
                            "files": [{"name": "ops.txt", "content_base64": base64.b64encode(text.encode()).decode()}]})
    retrieval = StubRetrieval()
    runner = Experiments(store, recipes, datasets, connections, StubIngestion(), retrieval,
                         RecipeAgent(connections, retrieval.retrieve), Bm25Index(), lambda: {}, lambda: None)
    ing = recipes.create({"kind": "ingestion", "name": "i", "stages": {"embedding": {"option": "model", "model": GEMMA}}})
    ret = recipes.create({"kind": "retrieval", "name": "r", "stages": {"answer": {"option": "model", "model": GEMMA}}})
    payload = {"dataset_id": dataset["id"], "ingestion_recipes": [ing["id"]], "retrieval_recipes": [ret["id"]],
               "with_answers": True, "repeats": 1}
    return runner, payload, endpoint.chat_model


def wait_finished(runner, experiment_id):
    deadline = time.time() + 20
    while runner.get(experiment_id)["status"] in {"queued", "running"} and time.time() < deadline:
        time.sleep(0.02)
    return runner.get(experiment_id)


def test_experiment_case_records_tokens_and_cost_and_the_row_sums_them(tmp_path):
    # 1,000,000 input tokens at 1 USD per million: 1.0 USD per question.
    runner, payload, _ = answer_experiments(tmp_path, priced(1.0, 0.0))
    done = wait_finished(runner, runner.start(payload)["id"])
    assert done["status"] == "complete", done.get("error")
    case = done["results"][0]["metrics"]
    assert (case["input_tokens"], case["output_tokens"], case["cost"]) == (1_000_000, 0, pytest.approx(1.0))
    row = done["report"]["rows"][0]
    assert row["tokens"] == 4_000_000 and row["cost"] == pytest.approx(4.0) and row["cost_complete"] is True


def test_unpriced_experiment_counts_tokens_but_marks_the_cost_incomplete(tmp_path):
    runner, payload, _ = answer_experiments(tmp_path, priced(), tokens=(200, 50), questions=2)
    done = wait_finished(runner, runner.start(payload)["id"])
    assert done["status"] == "complete", done.get("error")
    case = done["results"][0]["metrics"]
    assert (case["input_tokens"], case["output_tokens"], case["cost"]) == (200, 50, None)
    row = done["report"]["rows"][0]
    assert row["tokens"] == 500 and row["cost"] is None and row["priced_cost"] == 0.0 and row["cost_complete"] is False  # unknown, never free


def test_priced_experiment_with_unreported_usage_has_unknown_cost_not_zero(tmp_path):
    # A priced model that reports no usage must not look free.
    runner, payload, _ = answer_experiments(tmp_path, priced(1.0, 1.0), tokens=None, questions=2)
    done = wait_finished(runner, runner.start(payload)["id"])
    assert done["status"] == "complete", done.get("error")
    assert done["results"][0]["metrics"]["cost"] is None
    assert done["report"]["rows"][0]["cost"] is None


def test_report_row_sums_case_tokens_and_costs():
    results = [{"ingestion_recipe": "i", "retrieval_recipe": "a", "repeat": 1, "case_id": str(n),
                "metrics": {"mrr": 1.0, "latency_ms": 5.0, "input_tokens": 100 * n, "output_tokens": 10 * n, "cost": 0.25 * n}}
               for n in (1, 2)]
    row = build_report(results, {"ingestion": [{"id": "i", "name": "I"}], "retrieval": [{"id": "a", "name": "A"}]}, True)["rows"][0]
    assert row["tokens"] == 330 and row["cost"] == pytest.approx(0.75) and row["cost_complete"] is True


def test_experiment_stops_when_the_running_cost_reaches_the_budget(tmp_path):
    # Each question costs exactly 1.0 USD; a 2.0 budget is reached, not passed, after the second question.
    runner, payload, chat = answer_experiments(tmp_path, priced(1.0, 0.0), questions=4)
    done = wait_finished(runner, runner.start({**payload, "budget_usd": 2.0})["id"])
    assert done["status"] == "stopped_budget", done.get("error")
    assert len(done["results"]) == 2 and chat.calls == 2, "no question may start after the budget is reached"
    row = done["report"]["rows"][0]
    assert row["cases"] == 2 and row["cost"] == pytest.approx(2.0)


def test_experiment_under_its_budget_completes_every_question(tmp_path):
    runner, payload, _ = answer_experiments(tmp_path, priced(1.0, 0.0), questions=3)
    done = wait_finished(runner, runner.start({**payload, "budget_usd": 100.0})["id"])
    assert done["status"] == "complete" and len(done["results"]) == 3
    assert done["payload"]["budget_usd"] == 100.0


@pytest.mark.parametrize("budget", [0, -1.0, "5", True])
def test_experiment_refuses_a_budget_that_is_not_a_positive_number(tmp_path, budget):
    runner, payload, _ = answer_experiments(tmp_path, priced(1.0, 0.0), questions=1)
    with pytest.raises(ExperimentRefused, match="budget_usd"):
        runner.start({**payload, "budget_usd": budget})
