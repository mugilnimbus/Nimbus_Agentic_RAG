"""The collaborators that every application use case shares. NimbusApplication wires them."""

from __future__ import annotations

from pathlib import Path

from application.adopted import AdoptedPipeline
from application.integrity import AssetIntegrityChecker
from application.jobs import JobQueue
from ingestion import IngestionPipeline
from llm import OpenAICompatibleClient
from prompts import PromptRepository
from storage import DataServices, FileStore, MetadataStore, ResilientMetadataEmbedder, RuntimeStore
from tooling import NimbusMCPServer


class ApplicationParts:
    root: Path
    prompts: PromptRepository
    runtime: RuntimeStore
    services: DataServices
    jobs: JobQueue
    file_store: FileStore
    llm: OpenAICompatibleClient
    image_model: str
    metadata_embedder: ResilientMetadataEmbedder
    metadata_store: MetadataStore
    ingestion: IngestionPipeline
    mcp: NimbusMCPServer
    mcp_url: str
    pipeline: AdoptedPipeline
    integrity: AssetIntegrityChecker
