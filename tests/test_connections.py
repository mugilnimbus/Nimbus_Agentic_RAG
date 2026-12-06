"""Contract tests of nimbus.app.connections. Fakes stand only at the outside edges: the endpoint and DNS."""

from __future__ import annotations

import sqlite3

import pytest
from pydantic import BaseModel

from connections import (
    ConnectionNotFound,
    ConnectionRefused,
    MethodRefused,
    ModelConnection,
    ModelConnections,
    ModelRef,
    SqliteConnectionStore,
    StructuredOutputFailed,
    StructuredOutputMethod,
)
from connections.application import EndpointUnavailable

JSON_SCHEMA = StructuredOutputMethod.JSON_SCHEMA
JSON_MODE = StructuredOutputMethod.JSON_MODE


class Rewrite(BaseModel):
    query: str


class FakeEndpoint:
    """An OpenAI-compatible server that refuses some methods, like LM Studio refuses json_mode."""

    def __init__(self, refuses=(), models=("chat-a", "embed-a"), list_fails=False, unavailable=False):
        self.refuses = set(refuses)
        self.models = list(models)
        self.list_fails = list_fails
        self.unavailable = unavailable
        self.calls: list[tuple[str, str]] = []
        self.keys: list[str] = []

    def list_models(self, base_url, api_key):
        self.keys.append(api_key)
        if self.list_fails:
            raise EndpointUnavailable("no /models")
        return self.models

    def structured(self, base_url, api_key, model, schema, method, messages, temperature):
        self.calls.append((model, method.value))
        self.keys.append(api_key)
        if self.unavailable:
            raise EndpointUnavailable("HTTP 400: context length exceeded")
        if method in self.refuses:
            raise MethodRefused(f"{method.value} is not supported")
        fields = {name: "ready" for name in schema.model_fields}
        return schema(**fields)


def public_resolver(host):
    return ["93.184.216.34"]


def private_resolver(host):
    return ["192.168.1.20"]


DEFAULT = ModelConnection("default", "http://127.0.0.1:1234/v1", "OPENAI_API_KEY", StructuredOutputMethod.AUTO)


def make(tmp_path, endpoint=None, environment=None, resolve=public_resolver):
    store = SqliteConnectionStore(tmp_path / "runtime.sqlite")
    service = ModelConnections(
        store, endpoint or FakeEndpoint(), environment if environment is not None else {"OPENAI_API_KEY": "local-key", "HOSTED_KEY": "sk-secret-123"},
        resolve, DEFAULT,
    )
    return service, store


def request(**overrides):
    payload = {"name": "hosted", "base_url": "https://api.example.com/v1", "api_key_env": "HOSTED_KEY", "structured_output": "auto", "test_model": "chat-a"}
    payload.update(overrides)
    return payload


def test_connections_safe_refuses_public_http(tmp_path):
    # connections.safe: http is allowed only to a loopback or private address
    service, _ = make(tmp_path)
    with pytest.raises(ConnectionRefused, match="must use https"):
        service.add(request(base_url="http://api.example.com/v1"))


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434/v1", "http://localhost:8000/v1", "http://10.0.0.5/v1", "http://lan-box:8000/v1"])
def test_connections_safe_allows_http_to_local_addresses(tmp_path, url):
    # connections.safe: branch "allowed" for loopback, private literal, and a host that resolves privately
    service, _ = make(tmp_path, resolve=private_resolver)
    assert service.add(request(base_url=url))["base_url"] == url


def test_connections_safe_refuses_unset_key_variable(tmp_path):
    # connections.safe: the key variable is set in .env, or the connection needs no key
    service, _ = make(tmp_path)
    with pytest.raises(ConnectionRefused, match="MISSING_KEY is not set"):
        service.add(request(api_key_env="MISSING_KEY"))


def test_connections_receive_refuses_a_key_in_place_of_a_variable_name(tmp_path):
    # connections.receive: api_key_env is a variable name, never the key
    service, _ = make(tmp_path)
    with pytest.raises(ConnectionRefused, match="name of a variable"):
        service.add(request(api_key_env="sk-secret-123"))


def test_connections_keep_never_stores_the_key(tmp_path):
    # connections: a connection stores the name of its key variable, never the key
    endpoint = FakeEndpoint()
    service, _ = make(tmp_path, endpoint=endpoint)
    service.add(request())
    assert "sk-secret-123" in endpoint.keys, "the probe must send the key to the endpoint"
    dump = "\n".join(sqlite3.connect(tmp_path / "runtime.sqlite").iterdump())
    assert "sk-secret-123" not in dump, "the key value was written to SQLite"


def test_connections_method_auto_saves_first_accepted_method(tmp_path):
    # connections.method: auto falls back past a refused method and keeps the first that works
    endpoint = FakeEndpoint(refuses={JSON_SCHEMA})
    service, _ = make(tmp_path, endpoint=endpoint)
    saved = service.add(request())
    assert saved["working_method"] == "json_mode", saved
    assert endpoint.calls == [("chat-a", "json_schema"), ("chat-a", "json_mode")]


def test_connections_method_fixed_method_refused_goes_to_browser(tmp_path):
    # connections.method: branch "otherwise" when a fixed method is refused
    service, store = make(tmp_path, endpoint=FakeEndpoint(refuses={JSON_MODE}))
    with pytest.raises(ConnectionRefused, match="json_mode refused"):
        service.add(request(structured_output="json_mode"))
    assert store.get("hosted") is None, "a refused connection must not be saved"


def test_connections_probe_without_model_list_needs_test_model(tmp_path):
    # connections.probe failure: an endpoint without a model list is probed with a model id typed by hand
    service, _ = make(tmp_path, endpoint=FakeEndpoint(list_fails=True))
    with pytest.raises(ConnectionRefused, match="Type a test_model"):
        service.add(request(test_model=""))
    assert service.add(request(test_model="chat-a"))["models"] == []


def test_connections_structured_refusal_moves_to_next_method_once_and_saves_it(tmp_path):
    # connections.probe failure: at run time, a refused saved method moves to the next method once and is saved
    endpoint = FakeEndpoint()
    service, store = make(tmp_path, endpoint=endpoint)
    service.add(request())
    endpoint.refuses = {JSON_SCHEMA}
    endpoint.calls.clear()
    first = service.structured(ModelRef("hosted", "chat-a"), Rewrite, [("user", "rewrite")])
    second = service.structured(ModelRef("hosted", "chat-a"), Rewrite, [("user", "rewrite")])
    assert first.query == second.query == "ready"
    assert endpoint.calls == [("chat-a", "json_schema"), ("chat-a", "json_mode"), ("chat-a", "json_mode")]
    assert store.get("hosted").working_method is JSON_MODE


def test_connections_structured_error_that_is_not_a_refusal_does_not_fall_back(tmp_path):
    # connections: only a method refusal changes the method; other errors fail the call
    endpoint = FakeEndpoint()
    service, store = make(tmp_path, endpoint=endpoint)
    service.add(request())
    endpoint.unavailable = True
    endpoint.calls.clear()
    with pytest.raises(StructuredOutputFailed, match="context length"):
        service.structured(ModelRef("hosted", "chat-a"), Rewrite, [("user", "rewrite")])
    assert endpoint.calls == [("chat-a", "json_schema")]
    assert store.get("hosted").working_method is JSON_SCHEMA


def test_connections_default_follows_env_and_cannot_be_deleted(tmp_path):
    # connections: the connection "default" comes from OPENAI_BASE_URL and cannot be deleted
    service, _ = make(tmp_path)
    assert service.listing()[0]["name"] == "default"
    with pytest.raises(ConnectionRefused, match="cannot be deleted"):
        service.delete("default")
    with pytest.raises(ConnectionNotFound):
        service.delete("nothing")


def test_connections_model_ref_refuses_unknown_connection(tmp_path):
    # connections: a model stage names a saved connection
    service, _ = make(tmp_path)
    with pytest.raises(ConnectionNotFound):
        service.structured(ModelRef("absent", "chat-a"), Rewrite, [("user", "x")])


def test_connections_env_keeps_langsmith_tracing_off(tmp_path, monkeypatch):
    # SECURITY: langsmith comes with LangChain; Nimbus keeps LANGSMITH_TRACING off, even when .env turns it on
    from config import load_env_file

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    env = tmp_path / ".env"
    env.write_text("LANGCHAIN_TRACING_V2=true\n", encoding="utf-8")
    load_env_file(env)
    import os

    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"
