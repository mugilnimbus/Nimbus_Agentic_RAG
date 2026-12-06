"""Use cases of nimbus.app.connections: add, list, delete, and call a model with structured output."""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from contextvars import ContextVar
from dataclasses import replace
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping, Protocol, Sequence, TypeVar

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from config import LOCAL_KEY, EmbeddingEndpoint, endpoint_host, redact_credentials, retry_model_load
from connections.domain import (
    DEFAULT_CONNECTION,
    ConnectionNotFound,
    ConnectionRefused,
    ModelConnection,
    ModelRef,
    Resolver,
    StructuredOutputFailed,
    StructuredOutputMethod,
    check_connection_allowed,
    receive_connection,
)
from llm.usage import Usage, capture_usage, cost, prompt_version, total_of

Schema = TypeVar("Schema", bound=BaseModel)

_LOGGER = logging.getLogger(__name__)


def log_model_load_retry(operation: str, attempt: int, delay: float, error: BaseException) -> None:
    """The on_retry callback the apps pass: one warning per retry, with the error stripped of credentials."""
    _LOGGER.warning("model_load_retry operation=%s attempt=%d retry_in_seconds=%.2f error=%s",
                    operation, attempt, delay, redact_credentials(error)[:300])


class MethodRefused(Exception):
    """The endpoint refused a structured output method with HTTP 400. Raised by an Endpoint."""


class EndpointUnavailable(Exception):
    """The endpoint did not answer, or answered with an error that is not a method refusal."""


class Endpoint(Protocol):
    """An OpenAI-compatible server, reached with a base URL and an optional key."""

    def list_models(self, base_url: str, api_key: str) -> list[str]: ...

    def structured(
        self,
        base_url: str,
        api_key: str,
        model: str,
        schema: type[Schema],
        method: StructuredOutputMethod,
        messages: Sequence[tuple[str, str]],
        temperature: float,
        **options: Any,
    ) -> Schema: ...

    def embed(self, base_url: str, api_key: str, model: str, texts: Sequence[str]) -> list[list[float]]: ...

    def chat(self, base_url: str, api_key: str, model: str, temperature: float, **options: Any) -> BaseChatModel: ...


class ConnectionStore(Protocol):
    def all(self) -> list[ModelConnection]: ...

    def get(self, name: str) -> ModelConnection | None: ...

    def save(self, connection: ModelConnection) -> None: ...

    def delete(self, name: str) -> bool: ...


class UsageLedger:
    """The model calls of one unit of work (one experiment case): tokens, and cost at each connection's price."""

    def __init__(self, connections: "ModelConnections") -> None:
        self._connections = connections
        self._calls: list[tuple[str, Usage]] = []
        self.lost = False  # a model call ran outside this ledger's context, so its tokens are missing

    def add(self, connection: str, usage: Usage) -> None:
        self._calls.append((connection, usage))

    def usage(self) -> Usage:
        total = sum((usage for _, usage in self._calls), Usage())
        return replace(total, known=False) if self.lost else total

    def cost(self) -> float | None:
        """USD of every call. None when any call has no price or no reported tokens. No calls cost 0."""
        priced, complete = self.priced_cost()
        return priced if complete else None

    def priced_cost(self) -> tuple[float, bool]:
        """USD of the calls that have a price, and whether every call had one."""
        total, complete = 0.0, not self.lost
        for name, usage in self._calls:
            try:
                value = cost(usage, self._connections.connection_named(name))
            except ConnectionNotFound:
                value = None
            if value is None:
                complete = False
            else:
                total += value
        return total, complete


class ProbeAnswer(BaseModel):
    """The small object the probe asks for."""

    answer: str


PROBE_MESSAGES = (("user", "Reply with the word ready in the answer field."),)


QUERY_VECTOR_CACHE = 512  # recent single-text embeddings kept by ModelConnections
QUERY_VECTOR_MAX_CHARS = 2000  # longer single texts (a chunk, not a query) are never cached


class ModelConnections:
    """nimbus.app.connections: keeps named endpoints and calls their models with structured output."""

    def __init__(
        self,
        store: ConnectionStore,
        endpoint: Endpoint,
        environment: Mapping[str, str],
        resolve: Resolver,
        default: ModelConnection,
        embedding_default: EmbeddingEndpoint | None = None,
        on_retry: Callable[[str, int, float, BaseException], None] | None = None,
        on_call: Callable[[dict], None] | None = None,
    ) -> None:
        self._on_call = on_call  # Called with one event per structured call, with its prompt_version, never the prompt.
        # Called as (operation, attempt, delay, error) each time a cancelled model load is retried.
        self._on_retry = on_retry
        # (base_url, api_key) for the default connection's embeddings when they live on a second server.
        same = embedding_default is None or embedding_default[0] == default.base_url
        self._embedding_default = None if same else embedding_default
        self._store = store
        self._endpoint = endpoint
        self._environment = environment
        self._resolve = resolve
        self._lock = threading.Lock()
        self._ledger: ContextVar[UsageLedger | None] = ContextVar("nimbus_usage_ledger", default=None)
        # The vectors of recent single texts (queries), by connection, server, model, and text. A retrieval embeds
        # its query once for the metadata branch and once for the content branch, at the same time; the second
        # call waits for the first instead of asking the server again.
        self._query_vectors: OrderedDict[tuple[str, str, str, str], Future[list[float]]] = OrderedDict()
        self._query_lock = threading.Lock()
        self._open: list[UsageLedger] = []  # ledgers of the units of work running now, in any thread
        saved = store.get(DEFAULT_CONNECTION)
        # The default connection always follows .env; only its working method is kept.
        store.save(replace(default, working_method=saved.working_method if saved else None, models=saved.models if saved else ()))

    def listing(self) -> list[dict]:
        rows = [connection.public() for connection in sorted(self._store.all(), key=lambda item: (item.name != DEFAULT_CONNECTION, item.name))]
        for row in rows:
            if row["name"] == DEFAULT_CONNECTION:
                embedding_url = self._embedding_default.base_url if self._embedding_default else row["base_url"]
                row["embedding_host"] = endpoint_host(embedding_url)  # host only, never a key
        return rows

    def add(self, payload: object) -> dict:
        """receive -> safe -> probe -> method -> keep."""
        connection, test_model = receive_connection(payload)
        if self._store.get(connection.name):
            raise ConnectionRefused(f'A connection named "{connection.name}" exists. Delete it first.')
        check_connection_allowed(connection, self._environment, self._resolve)
        key = self._key(connection)
        try:
            models = tuple(self._endpoint.list_models(connection.base_url, key))
        except EndpointUnavailable as exc:
            if not test_model:
                raise ConnectionRefused(f"The endpoint gave no model list ({exc}). Type a test_model to probe it.") from exc
            models = ()
        if not test_model:
            raise ConnectionRefused("Choose a test_model from the model list, so the probe loads only that model.")
        working = self._probe_method(connection, key, test_model)
        saved = replace(connection, working_method=working, models=models)
        self._store.save(saved)
        return saved.public()

    @contextmanager
    def track(self) -> Iterator[UsageLedger]:
        """Every model call this thread makes inside the block lands in the ledger."""
        ledger = UsageLedger(self)
        token = self._ledger.set(ledger)
        with self._lock:
            self._open.append(ledger)
        try:
            yield ledger
        finally:
            with self._lock:
                self._open.remove(ledger)
            self._ledger.reset(token)

    def record_usage(self, connection: str, usage: Usage) -> None:
        """A caller that made a model call outside structured() (the chat model) reports its usage here."""
        ledger = self._ledger.get()
        if ledger is not None:
            ledger.add(connection, usage)
            return
        with self._lock:  # a thread that lost the context: no ledger can claim these tokens, so none may claim to be complete
            for open_ledger in self._open:
                open_ledger.lost = True

    def connection_named(self, name: str) -> ModelConnection:
        return self._connection(name)

    def models(self, name: str) -> tuple[str, ...] | None:
        """The listed model ids of a connection: empty when the endpoint has no list, None when it is unknown."""
        connection = self._store.get(name)
        return connection.models if connection else None

    def import_connection(self, connection: ModelConnection) -> None:
        """Keeps a copy of a connection that was already probed elsewhere. The safety check still runs here."""
        if connection.name == DEFAULT_CONNECTION:
            return
        check_connection_allowed(connection, self._environment, self._resolve)
        self._store.save(connection)

    def delete(self, name: str) -> None:
        if name == DEFAULT_CONNECTION:
            raise ConnectionRefused('The connection "default" comes from .env and cannot be deleted.')
        if not self._store.delete(name):
            raise ConnectionNotFound(f'No connection is named "{name}".')

    def structured(
        self,
        ref: ModelRef,
        schema: type[Schema],
        messages: Sequence[tuple[str, str]],
        temperature: float = 0.0,
        *,
        max_tokens: int | None = None,
    ) -> Schema:
        """Calls one model for one Pydantic object. A refused method moves to the next method once and is saved."""
        connection = self._connection(ref.connection)
        key = self._key(connection)
        options: dict[str, Any] = {"max_tokens": max_tokens} if max_tokens else {}
        refusals: list[str] = []
        started = time.perf_counter()
        for method in connection.methods_to_try():
            try:
                with capture_usage() as reported:
                    value = retry_model_load(
                        lambda: self._endpoint.structured(connection.base_url, key, ref.model, schema, method, messages, temperature, **options),
                        self._retry_note("structured"),
                    )
            except MethodRefused as exc:
                self.record_usage(connection.name, total_of(reported) if reported else Usage())  # a refusal spent nothing it reported
                refusals.append(f"{method.value}: {exc}")
                continue
            except EndpointUnavailable as exc:
                raise StructuredOutputFailed(f"{ref.connection}/{ref.model} failed: {exc}") from exc
            if method is not connection.working_method:
                self._remember(connection.name, method)
            usage = total_of(reported)
            self.record_usage(connection.name, usage)
            self._announce(ref, messages, usage, time.perf_counter() - started)
            return value
        raise StructuredOutputFailed(f"{ref.connection}/{ref.model} refused every structured output method: {'; '.join(refusals)}")

    def _announce(self, ref: ModelRef, messages: Sequence[tuple[str, str]], usage: Usage, seconds: float) -> None:
        """One event per structured call: the model, the tokens, and the prompt version. Never the prompt itself."""
        if self._on_call is None:
            return
        chosen = next((text for role, text in messages if role == "system"), messages[0][1] if messages else "")
        try:
            self._on_call({"operation": "structured_output", "status": "success", "connection": ref.connection, "model": ref.model,
                           "duration_ms": round(seconds * 1000, 3), "usage": usage.public(), "prompt_version": prompt_version(chosen)})
        except Exception:  # noqa: BLE001 - a log sink must never break a model call
            pass

    def embed(self, ref: ModelRef, texts: Sequence[str]) -> list[list[float]]:
        """Embeds texts with the model of one connection. A single text is served from the recent-query cache."""
        if len(texts) == 1 and len(str(texts[0])) <= QUERY_VECTOR_MAX_CHARS:
            return [self._embed_one(ref, texts[0])]
        return self._embed_now(ref, texts)

    def _embed_one(self, ref: ModelRef, text: str) -> list[float]:
        key = (ref.connection, self._connection(ref.connection).base_url, ref.model, str(text))
        with self._query_lock:
            future = self._query_vectors.get(key)
            owner = future is None
            if future is None:
                future = self._query_vectors[key] = Future()
                while len(self._query_vectors) > QUERY_VECTOR_CACHE:
                    self._query_vectors.popitem(last=False)
            else:
                self._query_vectors.move_to_end(key)
        if owner:
            try:
                future.set_result(self._embed_now(ref, [text])[0])
            except BaseException as exc:  # a failure is not cached: the next call asks the server again
                with self._query_lock:
                    if self._query_vectors.get(key) is future:
                        del self._query_vectors[key]
                future.set_exception(exc)
        return list(future.result())  # a copy, so a caller cannot change the cached vector

    def _embed_now(self, ref: ModelRef, texts: Sequence[str]) -> list[list[float]]:
        connection = self._connection(ref.connection)
        base_url, key = connection.base_url, self._key(connection)
        if ref.connection == DEFAULT_CONNECTION and self._embedding_default:
            base_url, key = self._embedding_default[0], self._embedding_default[1]
        try:
            return retry_model_load(lambda: self._endpoint.embed(base_url, key, ref.model, texts), self._retry_note("embed"))
        except EndpointUnavailable as exc:
            raise StructuredOutputFailed(f"{ref.connection}/{ref.model} embedding failed: {exc}") from exc

    def chat_model(
        self, ref: ModelRef, temperature: float = 0.0, *, max_tokens: int | None = None, reasoning_effort: str = "",
    ) -> BaseChatModel:
        """A chat model for tool calling, on the endpoint of one connection."""
        connection = self._connection(ref.connection)
        options: dict[str, Any] = {}
        if max_tokens:
            options["max_tokens"] = max_tokens
        if reasoning_effort and reasoning_effort != "none":
            options["reasoning_effort"] = reasoning_effort
        return self._endpoint.chat(connection.base_url, self._key(connection), ref.model, temperature, **options)

    def _retry_note(self, operation: str) -> Callable[[int, float, BaseException], None] | None:
        callback = self._on_retry
        if callback is None:
            return None
        return lambda attempt, delay, error: callback(operation, attempt, delay, error)

    def _probe_method(self, connection: ModelConnection, key: str, model: str) -> StructuredOutputMethod:
        """nimbus.app.connections.method: the first method that returns a valid object."""
        problems: list[str] = []
        for method in connection.structured_output.candidates():
            try:
                retry_model_load(
                    lambda: self._endpoint.structured(connection.base_url, key, model, ProbeAnswer, method, PROBE_MESSAGES, 0.0),
                    self._retry_note("probe"),
                )
                return method
            except MethodRefused as exc:
                problems.append(f"{method.value} refused: {exc}")
            except EndpointUnavailable as exc:
                problems.append(f"{method.value} failed: {exc}")
        raise ConnectionRefused(f"No structured output method worked with {model}: {'; '.join(problems)}")

    def _remember(self, name: str, method: StructuredOutputMethod) -> None:
        with self._lock:
            current = self._store.get(name)
            if current:
                self._store.save(replace(current, working_method=method))

    def _connection(self, name: str) -> ModelConnection:
        connection = self._store.get(name)
        if connection is None:
            raise ConnectionNotFound(f'No connection is named "{name}".')
        return connection

    def _key(self, connection: ModelConnection) -> str:
        if not connection.api_key_env:
            return LOCAL_KEY
        return self._environment.get(connection.api_key_env) or LOCAL_KEY
