"""Adapters of nimbus.app.connections: the SQLite store and the OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import socket
import sqlite3
import threading
from pathlib import Path
from typing import Any, Sequence, TypeVar

import httpx
import openai
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel

from config import is_model_load_cancellation
from llm.usage import report_usage, usage_from
from connections.application import EndpointUnavailable, MethodRefused
from connections.domain import ModelConnection, StructuredOutputMethod

Schema = TypeVar("Schema", bound=BaseModel)

# Words in an HTTP 400 body that show the server refused the output method, not the request.
METHOD_REFUSAL_WORDS = ("response_format", "json_schema", "json_object", "tool_choice", "tools")


class SqliteConnectionStore:
    """Keeps model connections in their own table. Never stores a key."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS model_connections (
                    name TEXT PRIMARY KEY,
                    base_url TEXT NOT NULL,
                    api_key_env TEXT NOT NULL,
                    structured_output TEXT NOT NULL,
                    working_method TEXT,
                    models_json TEXT NOT NULL DEFAULT '[]',
                    price_input_per_million REAL,
                    price_output_per_million REAL
                )"""
            )
            have = {row["name"] for row in db.execute("PRAGMA table_info(model_connections)")}
            for column in ("price_input_per_million", "price_output_per_million"):  # tables made before prices existed
                if column not in have:
                    db.execute(f"ALTER TABLE model_connections ADD COLUMN {column} REAL")

    def all(self) -> list[ModelConnection]:
        with self._connect() as db:
            return [self._row(row) for row in db.execute("SELECT * FROM model_connections").fetchall()]

    def get(self, name: str) -> ModelConnection | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM model_connections WHERE name = ?", (name,)).fetchone()
        return self._row(row) if row else None

    def save(self, connection: ModelConnection) -> None:
        with self._lock, self._connect() as db:
            db.execute(
                """INSERT INTO model_connections(name, base_url, api_key_env, structured_output, working_method, models_json,
                                                 price_input_per_million, price_output_per_million)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(name) DO UPDATE SET base_url = excluded.base_url, api_key_env = excluded.api_key_env,
                     structured_output = excluded.structured_output, working_method = excluded.working_method,
                     models_json = excluded.models_json, price_input_per_million = excluded.price_input_per_million,
                     price_output_per_million = excluded.price_output_per_million""",
                (
                    connection.name,
                    connection.base_url,
                    connection.api_key_env,
                    connection.structured_output.value,
                    connection.working_method.value if connection.working_method else None,
                    json.dumps(list(connection.models)),
                    connection.price_input_per_million,
                    connection.price_output_per_million,
                ),
            )

    def delete(self, name: str) -> bool:
        with self._lock, self._connect() as db:
            return db.execute("DELETE FROM model_connections WHERE name = ?", (name,)).rowcount > 0

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _row(row: sqlite3.Row) -> ModelConnection:
        working = row["working_method"]
        return ModelConnection(
            name=row["name"],
            base_url=row["base_url"],
            api_key_env=row["api_key_env"],
            structured_output=StructuredOutputMethod(row["structured_output"]),
            working_method=StructuredOutputMethod(working) if working else None,
            models=tuple(json.loads(row["models_json"] or "[]")),
            price_input_per_million=row["price_input_per_million"],
            price_output_per_million=row["price_output_per_million"],
        )


class OpenAICompatibleEndpoint:
    """Calls an OpenAI-compatible server through langchain-openai."""

    def __init__(self, timeout_seconds: float = 180.0, list_timeout_seconds: float = 10.0) -> None:
        self._timeout = timeout_seconds
        self._list_timeout = list_timeout_seconds
        # One embeddings client for each server, key, and model. Building one cost about 5 ms and a new HTTP
        # connection, on every query of a retrieval and every batch of an ingestion.
        self._embedders: dict[tuple[str, str, str], OpenAIEmbeddings] = {}
        self._embedders_lock = threading.Lock()

    def list_models(self, base_url: str, api_key: str) -> list[str]:
        try:
            response = httpx.get(
                f"{base_url.rstrip('/')}/models",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=self._list_timeout,
            )
            response.raise_for_status()
            rows = response.json().get("data") or []
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            raise EndpointUnavailable(f"model list failed: {exc}") from exc
        return [str(row["id"]) for row in rows if isinstance(row, dict) and row.get("id")][:500]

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
    ) -> Schema:
        chat = ChatOpenAI(
            base_url=base_url,
            api_key=api_key,  # type: ignore[arg-type]
            model=model,
            temperature=temperature,
            timeout=self._timeout,
            max_retries=0,
            **options,
        )
        prompt = list(messages)
        if method is StructuredOutputMethod.JSON_MODE:
            # JSON mode needs the schema in the prompt; the server only forces JSON.
            prompt.append(("system", "Reply only with one JSON object that matches this schema: " + json.dumps(schema.model_json_schema())))
        runnable = chat.with_structured_output(schema, method=method.value, include_raw=True)  # type: ignore[arg-type]
        try:
            result = runnable.invoke(prompt)
        except openai.BadRequestError as exc:
            text = str(exc).lower()
            if is_model_load_cancellation(exc):  # A load error is never a refusal, whatever words it contains.
                raise EndpointUnavailable(str(exc)[:300]) from exc
            if any(word in text for word in METHOD_REFUSAL_WORDS):
                raise MethodRefused(str(exc)[:300]) from exc
            raise EndpointUnavailable(str(exc)[:300]) from exc
        except (openai.APIError, httpx.HTTPError) as exc:
            raise EndpointUnavailable(str(exc)[:300]) from exc
        if isinstance(result, dict):
            report_usage(usage_from(result.get("raw")))
        parsed = result.get("parsed") if isinstance(result, dict) else None
        if not isinstance(parsed, schema):
            error = result.get("parsing_error") if isinstance(result, dict) else None
            raise EndpointUnavailable(f"the model gave no valid {schema.__name__}: {error}"[:300])
        return parsed


    def embed(self, base_url: str, api_key: str, model: str, texts: Sequence[str]) -> list[list[float]]:
        client = self._embedder(base_url, api_key, model)
        try:
            return client.embed_documents(list(texts))
        except (openai.APIError, httpx.HTTPError) as exc:
            raise EndpointUnavailable(str(exc)[:300]) from exc

    def _embedder(self, base_url: str, api_key: str, model: str) -> OpenAIEmbeddings:
        key = (base_url, api_key, model)
        with self._embedders_lock:
            client = self._embedders.get(key)
            if client is None:
                # LM Studio and most local servers take text, not token ids, so the length check stays off.
                client = OpenAIEmbeddings(
                    base_url=base_url, api_key=api_key, model=model,  # type: ignore[arg-type]
                    check_embedding_ctx_length=False, chunk_size=64, max_retries=0, timeout=self._timeout,
                )
                self._embedders[key] = client
            return client

    def chat(self, base_url: str, api_key: str, model: str, temperature: float, **options: Any) -> ChatOpenAI:
        return ChatOpenAI(
            base_url=base_url, api_key=api_key, model=model,  # type: ignore[arg-type]
            temperature=temperature, timeout=self._timeout, max_retries=0, streaming=True, stream_usage=True, **options,  # streamed replies report their tokens
        )


def resolve_host(host: str) -> list[str]:
    """The addresses of a host name, for the http safety check."""
    return sorted({str(info[4][0]) for info in socket.getaddrinfo(host, None)})
