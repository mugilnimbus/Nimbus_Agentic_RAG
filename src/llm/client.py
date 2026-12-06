"""Reliable OpenAI Python SDK client with cache and complete telemetry hooks."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from array import array
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from typing import Any, Callable, Sequence

import httpx
from openai import OpenAI

from config import LOCAL_KEY, endpoint_host, redact_credentials, retry_model_load
from llm.usage import prompt_version


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        chat_model: str,
        embedding_model: str,
        event_sink: Callable[[dict], None] | None = None,
        embedding_base_url: str = "",
        embedding_api_key: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.embedding_base_url = (embedding_base_url or "").strip().rstrip("/") or self.base_url
        self.api_key = api_key
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.event_sink = event_sink
        self.content_limit = max(1000, int(os.environ.get("LLM_LOG_CONTENT_MAX_CHARS", "200000")))
        self.temperature = self._temperature(os.environ.get("LLM_TEMPERATURE"), 0.6)
        self.reasoning_effort = str(os.environ.get("OPENAI_REASONING_EFFORT", "none") or "").strip().lower()
        connect_timeout = max(1.0, float(os.environ.get("OPENAI_CONNECT_TIMEOUT_SECONDS", "5")))
        read_timeout = max(5.0, float(os.environ.get("OPENAI_READ_TIMEOUT_SECONDS", "180")))
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=api_key or LOCAL_KEY,
            max_retries=0,  # retry_model_load is the only retry policy
            timeout=httpx.Timeout(read_timeout, connect=connect_timeout, read=read_timeout, write=30.0, pool=5.0),
        )
        if self.embedding_base_url == self.base_url:
            self._second_embedding_client = None
        else:
            self._second_embedding_client = OpenAI(
                base_url=self.embedding_base_url,
                api_key=embedding_api_key or LOCAL_KEY,
                max_retries=0,
                timeout=httpx.Timeout(read_timeout, connect=connect_timeout, read=read_timeout, write=30.0, pool=5.0),
            )
        self._embedding_cache: OrderedDict[str, array] = OrderedDict()
        self._embedding_cache_lock = threading.Lock()
        self._embedding_cache_limit = 4096
        self._embedding_condition = threading.Condition()
        self._embedding_active = 0
        self._embedding_concurrency = 2
        self._embedding_batch_size = 64

    @property
    def _embedding_client(self) -> OpenAI:
        """The second embedding server when one is set; otherwise the chat client."""
        base = self._second_embedding_client or self._client
        # retry_model_load owns the retry policy for embeddings, so the SDK's own retries stay off.
        with_options = getattr(base, "with_options", None)
        return with_options(max_retries=0) if callable(with_options) else base

    @property
    def _chat_client(self) -> OpenAI:
        """The chat client without the SDK's own retries, so retry_model_load is the only retry policy."""
        with_options = getattr(self._client, "with_options", None)
        return with_options(max_retries=0) if callable(with_options) else self._client

    def _create_embeddings(self, **request):
        """One embeddings request; a model-load cancellation is retried and each retry is logged."""
        def note(attempt: int, delay: float, error: BaseException) -> None:
            self._emit(
                "embedding_retry", time.perf_counter(), self.embedding_model, self._text_record(str(request.get("input"))[:200]),
                None, status="retry", error=redact_credentials(error)[:300], extra={"attempt": attempt, "retry_in_seconds": round(delay, 2)},
            )

        return retry_model_load(lambda: self._embedding_client.embeddings.create(**request), note, self._sleep_without_slot)

    def _sleep_without_slot(self, delay: float) -> None:
        """A backoff wait inside an embedding slot gives the slot back, so other requests can use it."""
        with self._embedding_condition:
            self._embedding_active = max(0, self._embedding_active - 1)
            self._embedding_condition.notify_all()
        try:
            time.sleep(delay)
        finally:
            with self._embedding_condition:
                while self._embedding_active >= self._embedding_concurrency:
                    self._embedding_condition.wait()
                self._embedding_active += 1

    def configure_embeddings(self, *, concurrency: int, batch_size: int) -> dict:
        """Apply live, process-wide limits for this client's embedding requests."""
        with self._embedding_condition:
            self._embedding_concurrency = max(1, min(int(concurrency), 16))
            self._embedding_batch_size = max(1, min(int(batch_size), 256))
            self._embedding_condition.notify_all()
            return self.embedding_status()

    def embedding_status(self) -> dict:
        with self._embedding_condition:
            return {
                "concurrency": self._embedding_concurrency,
                "batch_size": self._embedding_batch_size,
                "active_requests": self._embedding_active,
            }

    @contextmanager
    def _embedding_slot(self):
        with self._embedding_condition:
            while self._embedding_active >= self._embedding_concurrency:
                self._embedding_condition.wait()
            self._embedding_active += 1
        try:
            yield
        finally:
            with self._embedding_condition:
                self._embedding_active = max(0, self._embedding_active - 1)
                self._embedding_condition.notify_all()

    def chat(
        self,
        messages: Sequence[dict],
        max_tokens: int = 900,
        model: str | None = None,
        temperature: float | None = None,
    ) -> str:
        selected_model = model or self.chat_model
        selected_temperature = self.temperature if temperature is None else self._temperature(temperature, self.temperature)
        selected_reasoning = self.reasoning_effort
        payload = self._sanitize_messages(messages)
        version = prompt_version(self._prompt_text(messages))
        started = time.perf_counter()
        try:
            request: dict[str, Any] = {
                "model": selected_model, "messages": list(messages), "temperature": selected_temperature,
                "max_tokens": max_tokens,
            }
            if selected_reasoning and selected_reasoning != "none":
                request["reasoning_effort"] = selected_reasoning
            def note(attempt: int, delay: float, error: BaseException) -> None:
                self._emit(
                    "chat_retry", time.perf_counter(), selected_model, payload, None,
                    status="retry", error=redact_credentials(error)[:300],
                    extra={"attempt": attempt, "retry_in_seconds": round(delay, 2), "prompt_version": version},
                )

            def send():
                return retry_model_load(lambda: self._chat_client.chat.completions.create(**request), note)

            try:
                response = send()
            except Exception as first_error:
                if "reasoning_effort" not in request or not self._unsupported_reasoning(first_error):
                    raise
                request.pop("reasoning_effort", None)
                response = send()
            content = response.choices[0].message.content
            if not isinstance(content, str):
                raise RuntimeError("Chat completion returned no text content.")
            output = content.strip()
            if not output:
                raise RuntimeError("Chat completion returned empty text content.")
            self._emit(
                "chat_completion", started, selected_model, payload, output,
                request_id=getattr(response, "_request_id", None), usage=self._usage(response),
                extra={
                    "max_tokens": max_tokens, "temperature": selected_temperature,
                    "reasoning_effort": selected_reasoning or None, "prompt_version": version,
                },
            )
            return output
        except Exception as exc:
            self._emit("chat_completion", started, selected_model, payload, None, status="error", error=redact_credentials(exc),
                       extra={"prompt_version": version})
            raise RuntimeError(f"Chat completion failed at {endpoint_host(self.base_url)}: {redact_credentials(exc)}") from exc

    def embed_text(self, text: str) -> array:
        value = str(text)
        cache_key = f"{self.embedding_model}\n{value}"
        started = time.perf_counter()
        cached = self.cached_embedding(cache_key)
        if cached is not None:
            self._emit(
                "embedding", started, self.embedding_model, self._text_record(value),
                {"dimensions": len(cached), "cache_hit": True}, extra={"cache_hit": True},
            )
            return cached
        try:
            with self._embedding_slot():
                response = self._create_embeddings(
                    model=self.embedding_model,
                    input=value,
                    encoding_format="float",
                )
            vector = array("f", (float(item) for item in response.data[0].embedding))
            self.normalize_vector(vector)
            self.store_embedding(cache_key, vector)
            self._emit(
                "embedding", started, self.embedding_model, self._text_record(value),
                {"dimensions": len(vector), "cache_hit": False},
                request_id=getattr(response, "_request_id", None), usage=self._usage(response),
                extra={"cache_hit": False},
            )
            return vector
        except Exception as exc:
            self._emit("embedding", started, self.embedding_model, self._text_record(value), None, status="error", error=redact_credentials(exc))
            raise RuntimeError(f"Embedding failed at {endpoint_host(self.embedding_base_url)}: {redact_credentials(exc)}") from exc

    def embed_texts(self, texts: Sequence[str]) -> list[array]:
        values = [str(text) for text in texts]
        if not values:
            return []
        with self._embedding_condition:
            batch_size = self._embedding_batch_size
            concurrency = self._embedding_concurrency
        batches = [
            values[start : start + batch_size]
            for start in range(0, len(values), batch_size)
        ]

        def embed_batch(batch: list[str]) -> list[array]:
            operation_started = time.perf_counter()
            input_record = [self._text_record(text, 4000) for text in batch]
            try:
                with self._embedding_slot():
                    response = self._create_embeddings(
                        model=self.embedding_model,
                        input=batch,
                        encoding_format="float",
                    )
                rows = sorted(response.data, key=lambda item: int(item.index))
                if len(rows) != len(batch):
                    raise RuntimeError("Embedding response count did not match the request batch.")
                batch_vectors = [array("f", (float(value) for value in row.embedding)) for row in rows]
                for text, vector in zip(batch, batch_vectors):
                    self.normalize_vector(vector)
                    self.store_embedding(f"{self.embedding_model}\n{text}", vector)
                self._emit(
                    "embedding_batch", operation_started, self.embedding_model, input_record,
                    {"vectors": len(batch_vectors), "dimensions": len(batch_vectors[0]) if batch_vectors else 0},
                    request_id=getattr(response, "_request_id", None), usage=self._usage(response),
                    extra={"batch_size": len(batch)},
                )
                return batch_vectors
            except Exception as exc:
                self._emit(
                    "embedding_batch", operation_started, self.embedding_model, input_record, None,
                    status="error", error=redact_credentials(exc), extra={"batch_size": len(batch)},
                )
                raise RuntimeError(f"Embedding batch failed at {endpoint_host(self.embedding_base_url)}: {redact_credentials(exc)}") from exc

        results: list[list[array] | None] = [None] * len(batches)
        if len(batches) == 1 or concurrency == 1:
            for index, batch in enumerate(batches):
                results[index] = embed_batch(batch)
        else:
            with ThreadPoolExecutor(
                max_workers=min(concurrency, len(batches)),
                thread_name_prefix="nimbus-embedding",
            ) as pool:
                futures = {
                    pool.submit(embed_batch, batch): index
                    for index, batch in enumerate(batches)
                }
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
        return [vector for batch in results if batch for vector in batch]

    def status(self) -> dict:
        started = time.perf_counter()
        try:
            models = self._client.models.list()
            duration = (time.perf_counter() - started) * 1000
            return {"status": "ready", "models": len(models.data), "duration_ms": round(duration, 2)}
        except Exception as exc:
            return {"status": "unavailable", "error": str(exc), "duration_ms": round((time.perf_counter() - started) * 1000, 2)}

    def available_models(self) -> list[str]:
        models = self._client.models.list()
        return sorted({str(item.id) for item in models.data if str(getattr(item, "id", "")).strip()})

    def cached_embedding(self, key: str) -> array | None:
        with self._embedding_cache_lock:
            vector = self._embedding_cache.get(key)
            if vector is None:
                return None
            self._embedding_cache.move_to_end(key)
            return array("f", vector)

    def store_embedding(self, key: str, vector: array) -> None:
        with self._embedding_cache_lock:
            self._embedding_cache[key] = array("f", vector)
            self._embedding_cache.move_to_end(key)
            while len(self._embedding_cache) > self._embedding_cache_limit:
                self._embedding_cache.popitem(last=False)

    def cache_stats(self) -> dict:
        with self._embedding_cache_lock:
            return {
                "embedding_cache_entries": len(self._embedding_cache),
                "embedding_cache_limit": self._embedding_cache_limit,
            }

    def _emit(
        self,
        operation: str,
        started: float,
        model: str,
        input_value,
        output_value,
        *,
        status: str = "success",
        error: str | None = None,
        request_id: str | None = None,
        usage: dict | None = None,
        extra: dict | None = None,
    ) -> None:
        if not self.event_sink:
            return
        event = {
            "operation": operation,
            "model": model,
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            "status": status,
            "request_id": request_id,
            "usage": usage or {},
            "input": self._bounded(input_value),
            "output": self._bounded(output_value),
            "error": error,
            **(extra or {}),
        }
        try:
            self.event_sink(event)
        except Exception:
            pass

    def _sanitize_messages(self, messages: Sequence[dict]):
        result = []
        for message in messages:
            item = {"role": message.get("role"), "content": message.get("content")}
            if isinstance(item["content"], list):
                safe_parts = []
                for part in item["content"]:
                    safe = dict(part)
                    image = safe.get("image_url")
                    if isinstance(image, dict) and str(image.get("url") or "").startswith("data:"):
                        url = str(image["url"])
                        safe["image_url"] = {"url": f"[inline image omitted; {len(url)} characters]"}
                    safe_parts.append(safe)
                item["content"] = safe_parts
            result.append(item)
        return result

    @staticmethod
    def _prompt_text(messages: Sequence[dict]) -> str:
        """The system prompt, or the first message when there is none. Only its hash is logged."""
        chosen = next((item for item in messages if item.get("role") == "system"), messages[0] if messages else {})
        return str(chosen.get("content") or "")

    @staticmethod
    def _unsupported_reasoning(error: Exception) -> bool:
        message = str(error).lower()
        return any(marker in message for marker in ("reasoning_effort", "unknown field", "extra inputs", "unsupported parameter"))

    @staticmethod
    def _temperature(value, default: float) -> float:
        try:
            return max(0.0, min(float(value), 2.0))
        except (TypeError, ValueError):
            return float(default)

    def _text_record(self, value: str, limit: int | None = None) -> dict:
        maximum = limit or self.content_limit
        return {"text": value[:maximum], "characters": len(value), "truncated": len(value) > maximum}

    def _bounded(self, value):
        if value is None:
            return None
        try:
            encoded = json.dumps(value, ensure_ascii=False, default=str)
        except Exception:
            encoded = str(value)
        if len(encoded) <= self.content_limit:
            return value
        return {"truncated": True, "characters": len(encoded), "preview": encoded[:self.content_limit]}

    @staticmethod
    def _usage(response) -> dict:
        usage = getattr(response, "usage", None)
        if usage is None:
            return {}
        if hasattr(usage, "model_dump"):
            return usage.model_dump(exclude_none=True)
        return dict(usage) if isinstance(usage, dict) else {"value": str(usage)}

    @staticmethod
    def normalize_vector(vector: array) -> None:
        length = math.sqrt(sum(value * value for value in vector))
        if not length:
            return
        for index, value in enumerate(vector):
            vector[index] = value / length
