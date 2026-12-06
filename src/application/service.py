"""Nimbus agentic RAG application service: wires the collaborators, and offers every use case."""

from __future__ import annotations

import os
from pathlib import Path

from application.adopted import AdoptedPipeline, AppHooks, PipelineStore
from application.assets import AssetUseCases
from application.chat import ChatUseCases
from application.integrity import AssetIntegrityChecker, IntegrityPlane
from application.jobs import JobQueue
from application.observability import ObservabilityUseCases
from application.repair import RepairUseCases
from application.settings import SettingsUseCases, validate_settings
from config import embedding_endpoint, env_int, env_str
from connections import (
    ModelConnection,
    ModelConnections,
    OpenAICompatibleEndpoint,
    SqliteConnectionStore,
    StructuredOutputMethod,
    log_model_load_retry,
    price_from_env,
    resolve_host,
)
from domain.metadata import StorageTarget
from ingestion import IngestionPipeline
from llm import OpenAICompatibleClient
from prompts import PromptRepository
from retrieval import MetadataFirstRetriever
from storage import DataServices, FileStore, MetadataStore, ResilientMetadataEmbedder, RuntimeStore
from tooling import NimbusMCPServer

__all__ = ["NimbusApplication", "validate_settings"]


class NimbusApplication(AssetUseCases, RepairUseCases, ChatUseCases, SettingsUseCases, ObservabilityUseCases):
    def __init__(self, root: Path) -> None:
        self.root = root
        self.prompts = PromptRepository(
            override_root=root / "data" / "prompt-overrides"
        )
        self.runtime = RuntimeStore(root / "data" / "runtime.sqlite")
        self.services = DataServices()
        self.services.set_interaction_sink(self.runtime.log_interaction)
        self.services.check()
        self.jobs = JobQueue(self.runtime)
        self.file_store = FileStore(self.services)
        embedding = embedding_endpoint()
        self.llm = OpenAICompatibleClient(
            base_url=env_str("OPENAI_BASE_URL"),
            api_key=os.environ.get("OPENAI_API_KEY") or "local-key",
            chat_model=env_str("OPENAI_MODEL"),
            embedding_model=env_str("EMBEDDING_MODEL"),
            event_sink=self._record_llm_event,
            embedding_base_url=embedding.base_url,
            embedding_api_key=embedding.api_key,
        )
        self.image_model = os.environ.get("IMAGE_MODEL") or self.llm.chat_model
        self.metadata_embedder = ResilientMetadataEmbedder(self.llm.embed_text)
        self.metadata_store = MetadataStore(self.services, self.file_store, self.metadata_embedder)
        self.ingestion = IngestionPipeline(
            self, self.file_store, self.metadata_store, env_int("EXTRACTION_WORKERS", 8)
        )
        retriever = MetadataFirstRetriever(self.metadata_store, self.runtime.record_timing)
        self.mcp = NimbusMCPServer(
            self._retrieve_tool, self._ingest_tool,
            default_mode=lambda: str(self.runtime.settings()["retrieval"].get("default_mode", "balanced")),
            default_databases=lambda: StorageTarget.parse_many(
                self.runtime.settings()["retrieval"].get(
                    "databases", ["vector", "graph", "sql"]
                )
            ),
            interaction=self.runtime.log_interaction,
        )
        self.mcp_url = ""
        runtime_path = root / "data" / "runtime.sqlite"
        self.pipeline = AdoptedPipeline(
            PipelineStore(runtime_path),
            ModelConnections(
                SqliteConnectionStore(runtime_path), OpenAICompatibleEndpoint(), os.environ, resolve_host,
                ModelConnection(
                    name="default",
                    base_url=env_str("OPENAI_BASE_URL").rstrip("/"),
                    api_key_env="OPENAI_API_KEY" if os.environ.get("OPENAI_API_KEY") else "",
                    structured_output=StructuredOutputMethod.AUTO,
                    price_input_per_million=price_from_env(os.environ.get("OPENAI_PRICE_INPUT_PER_MILLION"), "OPENAI_PRICE_INPUT_PER_MILLION"),
                    price_output_per_million=price_from_env(os.environ.get("OPENAI_PRICE_OUTPUT_PER_MILLION"), "OPENAI_PRICE_OUTPUT_PER_MILLION"),
                ),
                embedding_default=embedding,
                on_retry=log_model_load_retry,
                on_call=self._record_llm_event,
            ),
            self.ingestion, retriever, self.metadata_store, self.metadata_embedder,
            lambda: self.llm.chat_model, lambda: self.llm.embedding_model, root / "var" / "flashrank",
            AppHooks(
                settings=self.runtime.settings,
                image_model=lambda: self.image_model,
                instructions=self._agent_instructions,
                tools=self._chat_tools(),
                call_tool=self._call_chat_tool,
                model_event=self._record_llm_event,
                execution_step=self.runtime.record_execution_step,
            ),
        )
        self._model_catalog_cached_at = 0.0
        self._model_catalog_values = []
        self._model_catalog_error = ""
        self._apply_runtime_settings(self.runtime.settings())
        self.integrity = AssetIntegrityChecker(
            {
                "main": IntegrityPlane(self.metadata_store, self.file_store),
            },
            log=self.runtime.log,
            on_report=self._repair_from_originals,
        )
        self.runtime.log("info", "application", "startup", "Nimbus application initialized")
