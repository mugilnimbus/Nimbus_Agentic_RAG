"""Review fixes of Issue #12: usage across threads, error paths, whole-turn usage, prompt template versions."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult

from application.adopted import AppHooks
from connections import (
    ConnectionRefused,
    ModelConnections,
    ModelRef,
    SqliteConnectionStore,
    price_from_env,
)
from connections.application import MethodRefused
from llm.usage import Usage, bind_context, report_usage
from pipelines.agent import RecipeAgent
from tests.test_adopted_pipeline import make as make_pipeline
from tests.test_adopted_pipeline import settings as app_settings
from tests.test_testbench import FakeEndpoint
from tests.test_usage import GEMMA, priced, reply, tool_call


class ReportingEndpoint(FakeEndpoint):
    """A model endpoint that reports 7 input and 3 output tokens for each structured call."""

    def __init__(self, refuse_first: bool = False) -> None:
        super().__init__()
        self.refuse_first = refuse_first
        self.calls = 0

    def structured(self, base_url, api_key, model, schema, method, messages, temperature, **options):
        self.calls += 1
        if self.refuse_first and self.calls == 1:
            raise MethodRefused("response_format refused")
        report_usage(Usage(7, 3))
        return super().structured(base_url, api_key, model, schema, method, messages, temperature, **options)


def service(tmp_path, endpoint, default=None) -> ModelConnections:
    return ModelConnections(SqliteConnectionStore(tmp_path / "c.sqlite"), endpoint, {}, lambda host: ["127.0.0.1"],
                            default or priced(1.0, 1.0))


def structured(connections: ModelConnections):
    from pydantic import BaseModel

    class Ready(BaseModel):
        answer: str = "x"

    return connections.structured(ModelRef(**GEMMA), Ready, [("system", "S"), ("user", "u")])


# -- 1. threads --------------------------------------------------------------------------


def test_structured_call_on_a_pool_thread_is_counted_when_the_context_is_bound(tmp_path):
    connections = service(tmp_path, ReportingEndpoint())
    with connections.track() as ledger, ThreadPoolExecutor(2) as pool:
        list(pool.map(bind_context(lambda _: structured(connections)), range(3)))
    assert (ledger.usage().input_tokens, ledger.usage().output_tokens, ledger.usage().known) == (21, 9, True)


def test_structured_call_on_a_thread_that_lost_the_context_makes_the_ledger_unknown(tmp_path):
    connections = service(tmp_path, ReportingEndpoint())
    with connections.track() as ledger, ThreadPoolExecutor(1) as pool:
        pool.submit(structured, connections).result()
    assert ledger.usage().known is False and ledger.cost() is None


# -- 2. priced cost ---------------------------------------------------------------------


def test_priced_cost_counts_priced_calls_even_when_another_call_is_unpriced(tmp_path):
    connections = service(tmp_path, ReportingEndpoint())
    with connections.track() as ledger:
        structured(connections)  # default: 10 tokens at 1 USD per million
        connections.record_usage("default", Usage(1_000_000, 0))
        ledger.add("gone", Usage(5, 5))  # a connection that no longer exists has no price
    priced_cost, complete = ledger.priced_cost()
    assert priced_cost == pytest.approx(1.00001) and complete is False and ledger.cost() is None


# -- 3. error paths -----------------------------------------------------------------------


def test_a_refused_method_still_records_its_usage_and_the_next_method_counts(tmp_path):
    endpoint = ReportingEndpoint(refuse_first=True)
    connections = service(tmp_path, endpoint)
    with connections.track() as ledger:
        structured(connections)
    assert endpoint.calls == 2
    assert (ledger.usage().input_tokens, ledger.usage().known) == (7, True)


class _FailsAfterOneReply(BaseChatModel):
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "fails"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("model server went away")
        return ChatResult(generations=[ChatGeneration(message=tool_call((40, 5)))])


def test_a_failed_agent_turn_still_records_the_tokens_of_the_replies_it_got(tmp_path):
    endpoint = FakeEndpoint()
    endpoint.chat_model = _FailsAfterOneReply()
    connections = service(tmp_path, endpoint)
    agent = RecipeAgent(connections, lambda query, recipe: {"sources": []})
    recipe = {"stages": {"answer": {"option": "model", "model": GEMMA}, "mode": {"option": "balanced"},
                         "policy": {"option": "model_decides"}}}
    with connections.track() as ledger:
        with pytest.raises(RuntimeError):
            agent.answer("Which port?", recipe)
    assert (ledger.usage().input_tokens, ledger.usage().output_tokens) == (40, 5)


# -- 4. the whole chat turn ---------------------------------------------------------------


def test_chat_turn_usage_includes_the_structured_calls_made_during_retrieval(tmp_path):
    endpoint = ReportingEndpoint()
    endpoint.chat_model.replies[:] = [tool_call((1, 1)), reply("Port 7443 [1].", (5, 2))]
    pipeline, *_ = make_pipeline(tmp_path, endpoint, hooks=AppHooks(settings=app_settings))
    retrievals: list[str] = []

    def retrieve(query, recipe):
        retrievals.append(query)
        structured(pipeline._connections)  # a query transform or reranker calling a model
        return {"sources": [], "trace": [], "timings_ms": {}}

    pipeline._retrieve_for_agent = retrieve
    result = pipeline.run("Which port?", "", app_settings())
    assert retrievals
    assert result["usage"] == {"input_tokens": 6 + 7 * len(retrievals), "output_tokens": 3 + 3 * len(retrievals), "known": True}


# -- 5. prompt version names the template --------------------------------------------------


def test_two_turns_with_different_history_share_one_prompt_version(tmp_path):
    endpoint = FakeEndpoint()
    endpoint.chat_model.replies[:] = [reply("Port 7443 [1].", (5, 2)), reply("Port 7443 [1].", (5, 2))]
    events: list[dict] = []
    pipeline, *_ = make_pipeline(tmp_path, endpoint, hooks=AppHooks(settings=app_settings, model_event=events.append))
    pipeline.run("Which port?", "user: hello", app_settings())
    pipeline.run("Which port?", "user: something quite different\nassistant: yes", app_settings())
    assert len(events) >= 2 and len({event["prompt_version"] for event in events}) == 1


# -- 8. structured-call events --------------------------------------------------------------


def test_structured_call_event_carries_the_prompt_version_and_never_the_prompt(tmp_path):
    from llm.usage import prompt_version

    events: list[dict] = []
    connections = ModelConnections(SqliteConnectionStore(tmp_path / "c.sqlite"), ReportingEndpoint(), {}, lambda host: ["127.0.0.1"],
                                   priced(), on_call=events.append)
    structured(connections)
    assert events[0]["prompt_version"] == prompt_version("S") and "S" not in str({k: v for k, v in events[0].items() if k != "prompt_version"})
    assert events[0]["usage"] == {"input_tokens": 7, "output_tokens": 3, "known": True}


# -- 6. the default connection price from .env ------------------------------------------------


@pytest.mark.parametrize("text, wanted", [(None, None), ("", None), ("  ", None), ("0", 0.0), ("2.5", 2.5)])
def test_price_from_env_reads_a_number_or_nothing(text, wanted):
    assert price_from_env(text, "X") == wanted


@pytest.mark.parametrize("text", ["cheap", "-1", "nan"])
def test_price_from_env_refuses_a_bad_value(text):
    with pytest.raises(ConnectionRefused):
        price_from_env(text, "X")


def test_default_connection_keeps_its_price_on_every_start(tmp_path):
    for _ in range(2):
        connections = service(tmp_path, FakeEndpoint(), priced(3.0, 9.0))
    row = connections.listing()[0]
    assert (row["name"], row["price_input_per_million"], row["price_output_per_million"]) == ("default", 3.0, 9.0)


# -- 9. migration -----------------------------------------------------------------------------


def test_migration_runs_twice_and_old_rows_keep_no_price(tmp_path):
    path = tmp_path / "c.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE model_connections (name TEXT PRIMARY KEY, base_url TEXT NOT NULL, api_key_env TEXT NOT NULL,
                      structured_output TEXT NOT NULL, working_method TEXT, models_json TEXT NOT NULL DEFAULT '[]')""")
        db.execute("INSERT INTO model_connections VALUES ('old', 'https://old.example.com/v1', '', 'auto', NULL, '[]')")
    SqliteConnectionStore(path)
    store = SqliteConnectionStore(path)  # the second open must not fail on the columns that now exist
    old = store.get("old")
    assert old is not None and (old.price_input_per_million, old.price_output_per_million) == (None, None)
