"""The test bench data plane: the Nimbus phases and stores, in the test bench namespaces.

The bucket, the Qdrant collections, the Neo4j labels, and the PostgreSQL database are the test
bench's own. The RAG app data is never read or changed.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from config import embedding_endpoint, env_int, env_str
from ingestion import IngestionPipeline
from llm import OpenAICompatibleClient
from prompts import PromptRepository
from retrieval import MetadataFirstRetriever
from storage import DataServices, FileStore, MetadataStore, ResilientMetadataEmbedder, RuntimeStore


class BenchPlane:
    """Storage, extraction, and the store calls that the test bench graphs run on."""

    def __init__(self, root: Path, prompts: PromptRepository) -> None:
        self.root = root
        self.prompts = prompts
        self.runtime = RuntimeStore(root / "data" / "evaluation-runtime.sqlite")
        self.services = DataServices.evaluation()
        self.services.set_interaction_sink(self.runtime.log_interaction)
        self.services.check()
        self.file_store = FileStore(self.services)
        # Extraction (vision and agentic chunking) uses the default endpoint from .env.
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
        self.metadata_embedder.fallback_enabled = False  # a test bench result never mixes in feature-hash vectors
        self.metadata_store = MetadataStore(self.services, self.file_store, self.metadata_embedder)
        self.ingestion = IngestionPipeline(self, self.file_store, self.metadata_store, env_int("EXTRACTION_WORKERS", 8))
        self.retriever = MetadataFirstRetriever(self.metadata_store, self.runtime.record_timing)
        self.runtime.log("info", "testbench", "startup", "Test bench data plane initialized", context=self.isolation())

    def isolation(self) -> dict:
        assets = self.metadata_store.assets()
        return {
            "scope": "test-bench-only",
            "assets": len(assets),
            "units": sum(int(asset.get("unit_count") or 0) for asset in assets),
            "postgres_database": self.services._postgres_status().get("database"),
            "qdrant_collections": [self.metadata_store.metadata_vectors.collection, self.metadata_store.detail_vectors.collection],
            "neo4j_labels": [self.metadata_store.graph_asset_label, self.metadata_store.graph_metadata_label, self.metadata_store.graph_detail_label],
            "minio_bucket": self.services.minio_bucket,
            "runtime_database": str(self.runtime.path),
        }

    def health(self) -> dict:
        return {"ok": True, "services": self.services.status(), "isolation": self.isolation()}

    def clear_data(self) -> dict:
        """Clear DBs: the test bench indexes, manifests, and files. The Qdrant collections are deleted, so a new embedding size fits."""
        result = self.metadata_store.clear_all()
        self.runtime.log("warning", "testbench", "data_cleared", "Test bench databases and object storage were cleared", context=result)
        return result

    def clear_history(self) -> dict:
        """Clear runs: test bench jobs, traces, timelines, and logs."""
        before = {"jobs": len(self.runtime.jobs(1000))}
        self.runtime.clear_operational_data()
        return {"removed": before}

    def require_idle(self) -> None:
        """The test bench runs one experiment at a time; the experiment lock guards it."""

    def extract_image_source_text(self, document_name: str, image_data: str, mime_type: str) -> str:
        data_url = f"data:{mime_type};base64,{image_data}"
        return self.llm.chat(
            [
                {"role": "system", "content": self.prompts.system("ingestion/document_vision/source_extraction_system")},
                {"role": "user", "content": [
                    {"type": "text", "text": self.prompts.render("ingestion/document_vision/source_extraction_request", document_name=document_name)},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ]},
            ],
            max_tokens=4000,
            model=self.image_model,
            temperature=0.2,
        )

    def _record_llm_event(self, event: dict) -> None:
        operation = str(event.get("operation") or "model_call")
        status = str(event.get("status") or "success")
        duration = float(event.get("duration_ms", 0.0) or 0.0)
        interaction_id = str(event.get("request_id") or f"llm_{time.time_ns()}")
        self.runtime.log_interaction(
            category="llm", subcategory=operation, source_component="testbench", target_component="model",
            event=operation, message=f"{event.get('model')} {operation} {status}", duration_ms=duration,
            status=status, context={key: value for key, value in event.items() if key not in {"input", "output"}},
            interaction_id=interaction_id,
        )
        self.runtime.record_timing(
            "llm", operation, duration, status=status,
            metadata={"model": event.get("model"), "usage": event.get("usage") or {},
                      "input_characters": len(json.dumps(event.get("input"), ensure_ascii=False, default=str))},
            category="llm", subcategory=operation, source_component="testbench", target_component="model",
            interaction_id=interaction_id, mirror_log=False,
        )

    def close(self) -> None:
        self.services.close()
