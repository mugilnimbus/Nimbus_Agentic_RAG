"""Settings: runtime settings, their validation, the model catalog, and the editable prompts."""

from __future__ import annotations

import time

from application.parts import ApplicationParts
from domain.metadata import StorageTarget
from retrieval.plan import choice as plan_choice, legacy_graph_expansion


class SettingsUseCases(ApplicationParts):
    _model_catalog_cached_at: float
    _model_catalog_values: list[str]
    _model_catalog_error: str

    def prompt_catalog(self) -> list[dict]:
        return self.prompts.catalog()

    def update_prompt(self, payload: dict) -> dict:
        prompt = self.prompts.update(
            str(payload.get("id") or ""),
            payload.get("content"),
            str(payload.get("expected_revision") or "") or None,
        )
        self.runtime.log(
            "info",
            "prompts",
            "updated",
            f"Updated runtime prompt {prompt['id']}",
            category="internal",
            subcategory="prompt_config",
            source_component="dashboard",
            target_component="prompt_repository",
            status="success",
            context={
                "prompt_id": prompt["id"],
                "source": prompt["source"],
                "revision": prompt["revision"],
            },
        )
        return prompt

    def reset_prompt(self, payload: dict) -> dict:
        prompt = self.prompts.reset(
            str(payload.get("id") or ""),
            str(payload.get("expected_revision") or "") or None,
        )
        self.runtime.log(
            "info",
            "prompts",
            "reset",
            f"Restored default runtime prompt {prompt['id']}",
            category="internal",
            subcategory="prompt_config",
            source_component="dashboard",
            target_component="prompt_repository",
            status="success",
            context={
                "prompt_id": prompt["id"],
                "source": prompt["source"],
                "revision": prompt["revision"],
            },
        )
        return prompt

    def settings(self) -> dict:
        settings = self.runtime.settings()
        models = settings["models"]
        models["chat_model"] = str(models.get("chat_model") or self.llm.chat_model)
        models["image_model"] = str(models.get("image_model") or self.image_model)
        models["embedding_model"] = self.llm.embedding_model
        available, error = self._model_catalog()
        models["available_models"] = available
        models["available_chat_models"] = [
            model for model in available
            if model != self.llm.embedding_model and "embed" not in model.lower()
        ]
        models["catalog_error"] = error
        models["embedding_requires_reindex"] = True
        return settings

    def update_settings(self, payload: dict) -> dict:
        validated = validate_settings(payload, self.llm.embedding_model)
        settings = self.runtime.update_settings(validated)
        self._apply_runtime_settings(settings)
        return self.settings()

    def _apply_runtime_settings(self, settings: dict) -> None:
        models = settings.get("models") or {}
        generation = settings.get("generation") or {}
        ingestion = settings.get("ingestion") or {}
        retrieval = settings.get("retrieval") or {}
        chat_model = str(models.get("chat_model") or "").strip()
        image_model = str(models.get("image_model") or "").strip()
        if chat_model:
            self.llm.chat_model = chat_model
        if image_model:
            self.image_model = image_model
        self.llm.reasoning_effort = str(models.get("reasoning_effort") or "none").strip().lower()
        self.llm.temperature = float(generation.get("response_temperature", 0.6))
        self.llm.content_limit = int(generation.get("log_content_max_chars", 200000))
        self.llm.configure_embeddings(
            concurrency=int(ingestion.get("embedding_concurrency", 2)),
            batch_size=int(ingestion.get("embedding_batch_size", 64)),
        )
        self.jobs.configure(
            max_workers=int(ingestion.get("ingestion_concurrency", 4)),
            max_queued=int(ingestion.get("max_queued_ingestions", 100)),
        )
        self.metadata_embedder.fallback_enabled = bool(retrieval.get("metadata_embedding_fallback", True))

    def _model_catalog(self) -> tuple[list[str], str]:
        if time.monotonic() - self._model_catalog_cached_at > 30:
            try:
                self._model_catalog_values = self.llm.available_models()
                self._model_catalog_error = ""
            except Exception as exc:
                self._model_catalog_error = str(exc)
            self._model_catalog_cached_at = time.monotonic()
        configured = {self.llm.chat_model, self.image_model, self.llm.embedding_model}
        return sorted({*self._model_catalog_values, *configured}), self._model_catalog_error


def validate_settings(payload: dict, current_embedding_model: str = "") -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Settings must be an object.")
    result: dict = {}
    if isinstance(payload.get("models"), dict):
        values = payload["models"]
        embedding_model = str(values.get("embedding_model") or current_embedding_model).strip()
        if current_embedding_model and embedding_model != current_embedding_model:
            raise ValueError("Changing the embedding model requires a vector reindex and cannot be applied here.")
        reasoning = str(values.get("reasoning_effort") or "none").strip().lower()
        if reasoning not in {"none", "low", "medium", "high"}:
            raise ValueError("Reasoning effort must be none, low, medium, or high.")
        chat_model = str(values.get("chat_model") or "").strip()[:300]
        image_model = str(values.get("image_model") or chat_model).strip()[:300]
        if current_embedding_model and current_embedding_model in {chat_model, image_model}:
            raise ValueError("The embedding model cannot be selected as a chat or image model.")
        result["models"] = {
            "chat_model": chat_model,
            "image_model": image_model,
            "embedding_model": current_embedding_model,
            "reasoning_effort": reasoning,
            "inference_concurrency": max(
                1, min(int(values.get("inference_concurrency", 4)), 32)
            ),
            "context_length": max(
                2048, min(int(values.get("context_length", 65536)), 262144)
            ),
        }
    if isinstance(payload.get("generation"), dict):
        values = payload["generation"]
        result["generation"] = {
            "response_temperature": max(0.0, min(float(values.get("response_temperature", 0.6)), 2.0)),
            "answer_max_tokens": max(64, min(int(values.get("answer_max_tokens", 1800)), 32768)),
            "log_content_max_chars": max(1000, min(int(values.get("log_content_max_chars", 200000)), 2000000)),
        }
    if isinstance(payload.get("ingestion"), dict):
        values = payload["ingestion"]
        result["ingestion"] = {
            "ocr_enabled": bool(values.get("ocr_enabled", True)),
            "whisper_model": str(values.get("whisper_model") or "base")[:80],
            "whisper_language": str(values.get("whisper_language") or "")[:20],
            "tesseract_language": str(values.get("tesseract_language") or "eng")[:40],
            "ingestion_concurrency": max(
                1, min(int(values.get("ingestion_concurrency", 4)), 32)
            ),
            "max_queued_ingestions": max(
                1, min(int(values.get("max_queued_ingestions", 100)), 10000)
            ),
            "extraction_workers": max(1, min(int(values.get("extraction_workers", 8)), 32)),
            "storage_writer_concurrency": max(
                1, min(int(values.get("storage_writer_concurrency", 3)), 6)
            ),
            "embedding_concurrency": max(
                1, min(int(values.get("embedding_concurrency", 2)), 16)
            ),
            "embedding_batch_size": max(
                1, min(int(values.get("embedding_batch_size", 64)), 256)
            ),
            "max_file_mb": max(1, min(int(values.get("max_file_mb", 220)), 2048)),
            "extract_embedded_drawings": bool(values.get("extract_embedded_drawings", True)),
            "max_embedded_drawings": max(0, min(int(values.get("max_embedded_drawings", 20)), 200)),
            "fixed_size_words": max(20, min(int(values.get("fixed_size_words", 260)), 5000)),
            "sentence_max_words": max(20, min(int(values.get("sentence_max_words", 220)), 5000)),
            "paragraph_max_words": max(20, min(int(values.get("paragraph_max_words", 320)), 5000)),
            "recursive_max_words": max(20, min(int(values.get("recursive_max_words", 260)), 5000)),
            "semantic_similarity_threshold": max(0.0, min(float(values.get("semantic_similarity_threshold", 0.62)), 1.0)),
            "semantic_max_words": max(20, min(int(values.get("semantic_max_words", 300)), 5000)),
            "structure_max_words": max(20, min(int(values.get("structure_max_words", 360)), 5000)),
            "sliding_window_words": max(20, min(int(values.get("sliding_window_words", 260)), 5000)),
            "sliding_window_overlap": max(0, min(int(values.get("sliding_window_overlap", 60)), 4999)),
            "parent_chunk_words": max(40, min(int(values.get("parent_chunk_words", 700)), 10000)),
            "child_chunk_words": max(20, min(int(values.get("child_chunk_words", 180)), 5000)),
            "agentic_max_chunks": max(1, min(int(values.get("agentic_max_chunks", 24)), 200)),
            "query_aware_max_words": max(20, min(int(values.get("query_aware_max_words", 300)), 5000)),
            "contextual_chunk_headers": bool(values.get("contextual_chunk_headers", False)),
        }
    if isinstance(payload.get("retrieval"), dict):
        values = payload["retrieval"]
        default_mode = str(values.get("default_mode") or "balanced").strip().lower()
        if default_mode not in {"fast", "balanced", "deep"}:
            raise ValueError("Default mode must be fast, balanced, or deep.")
        top_k = max(1, min(int(values.get("top_k", 6)), 20))
        reranker_model = str(values.get("reranker_model") or "").strip()[:300]
        if current_embedding_model and reranker_model == current_embedding_model:
            raise ValueError(
                "The embedding model cannot be selected as the reranker model."
            )
        result["retrieval"] = {
            "default_mode": default_mode,
            "databases": list(StorageTarget.parse_many(
                values["databases"]
                if "databases" in values
                else ["vector", "graph", "sql"]
            )),
            "top_k": top_k,
            "search_scope": plan_choice("search_scope", values.get("search_scope"), "hybrid"),
            "query_transform": plan_choice("query_transform", values.get("query_transform"), "none"),
            "multi_query_count": max(1, min(int(values.get("multi_query_count", 3)), 5)),
            "fusion": plan_choice("fusion", values.get("fusion"), "rrf"),
            "rrf_k": max(1, min(int(values.get("rrf_k", 60)), 1000)),
            "graph_expansion": legacy_graph_expansion(values.get("graph_expansion", "auto")),
            "context_expansion": plan_choice("context_expansion", values.get("context_expansion"), "none"),
            "micro_query": bool(values.get("micro_query", True)),
            "max_agent_steps": max(2, min(int(values.get("max_agent_steps", 6)), 12)),
            "memory_messages": max(2, min(int(values.get("memory_messages", 16)), 100)),
            "source_max_chars": max(1000, min(int(values.get("source_max_chars", 12000)), 100000)),
            "metadata_embedding_fallback": bool(values.get("metadata_embedding_fallback", True)),
            "reranker": plan_choice("reranker", values.get("reranker"), "none"),
            "mmr_lambda": max(0.0, min(float(values.get("mmr_lambda", 0.7)), 1.0)),
            "reranker_model": reranker_model,
            "reranker_candidate_pool": max(
                top_k,
                min(int(values.get("reranker_candidate_pool", 12)), 40),
            ),
            "reranker_max_tokens": max(
                128, min(int(values.get("reranker_max_tokens", 700)), 4096)
            ),
            "reranker_temperature": max(
                0.0,
                min(float(values.get("reranker_temperature", 0.0)), 2.0),
            ),
        }
    return result
