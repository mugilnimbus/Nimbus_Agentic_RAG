"""Canonical asset ingestion pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from domain.metadata import (
    EXTRACTION_VERSION,
    CanonicalManifest,
    ChunkingStrategy,
    MetadataUnit,
    StorageTarget,
    sha256_bytes,
    stable_asset_id,
    stable_version_id,
    utc_now,
)
from chunking import ChunkingExtractor
from ingestion.primary import PrimaryExtraction, PrimaryExtractor
from storage import MetadataStore


@dataclass(frozen=True, slots=True)
class AssetIdentity:
    checksum: str
    asset_id: str
    version_id: str
    original_key: str


class IngestionPipeline:
    def __init__(self, extraction_ai, file_store, metadata_store: MetadataStore, extraction_workers: int = 4) -> None:
        self.file_store = file_store
        self.metadata_store = metadata_store
        self.primary = PrimaryExtractor(extraction_ai, extraction_workers)
        llm = getattr(extraction_ai, "llm", None)
        self.chunking = ChunkingExtractor(
            getattr(llm, "embed_text", None), llm, getattr(extraction_ai, "prompts", None)
        )

    def ingest(
        self,
        payload: dict,
        progress: Callable[[str, int, int, str], None] | None = None,
        timeline: Callable[..., object] | None = None,
    ) -> dict:
        """Run every phase in order: validate, extract, store the original, chunk, and persist."""
        strategy, databases = self.validate(payload, timeline)
        extracted = self.extract(payload, progress, timeline)
        identity = self.store_original(extracted, progress, timeline)
        units = self.chunk(strategy, extracted, identity, databases, payload, progress, timeline)
        return self.persist(payload, extracted, identity, strategy, databases, units, progress, timeline)

    @staticmethod
    def _measured(timeline, name: str, detail: str, operation, metadata=None):
        started_at = time.time()
        started = time.perf_counter()
        try:
            value = operation()
        except Exception as exc:
            if timeline:
                timeline(
                    name, round((time.perf_counter() - started) * 1000, 3), status="error",
                    detail=detail, metadata={"exception": type(exc).__name__, "error": str(exc)},
                    started_at=started_at,
                )
            raise
        if timeline:
            stage_metadata = metadata(value) if callable(metadata) else (metadata or {})
            timeline(
                name, round((time.perf_counter() - started) * 1000, 3), status="success",
                detail=detail, metadata=stage_metadata, started_at=started_at,
            )
        return value

    def validate(self, payload: dict, timeline=None) -> tuple[ChunkingStrategy, tuple[str, ...]]:
        strategy = self._measured(
            timeline, "chunking_validation", "Validate the selected chunking strategy",
            lambda: ChunkingStrategy.parse(payload.get("chunking_strategy")),
            lambda value: {"chunking_strategy": value.value},
        )
        databases = self._measured(
            timeline, "database_validation", "Validate the selected detail databases",
            lambda: StorageTarget.parse_many(payload.get("databases")),
            lambda value: {"databases": list(value)},
        )
        return strategy, databases

    def extract(self, payload: dict, progress=None, timeline=None) -> PrimaryExtraction:
        report = progress or (lambda _stage, _current, _total, _detail: None)
        report("primary_extraction", 2, 100, "Starting primary format extraction")

        def primary_progress(current: int, total: int, detail: str) -> None:
            mapped = 2 + round((current / max(1, total)) * 28)
            report("primary_extraction", mapped, 100, detail)

        return self._measured(
            timeline, "primary_extraction", "Extract primary content from the source",
            lambda: self.primary.extract(payload, primary_progress),
            lambda value: {
                "name": value.name, "primary_sources": len(value.sources),
                "bytes": len(value.original_bytes), "content_type": value.original_content_type,
            },
        )

    def store_original(self, extracted: PrimaryExtraction, progress=None, timeline=None) -> AssetIdentity:
        report = progress or (lambda _stage, _current, _total, _detail: None)

        def create_identity() -> AssetIdentity:
            checksum = sha256_bytes(extracted.original_bytes)
            asset_id = stable_asset_id(extracted.name, checksum)
            version_id = stable_version_id(asset_id)
            safe_name = extracted.original_filename.replace("/", "_").replace("\\", "_")
            return AssetIdentity(checksum, asset_id, version_id, f"originals/{asset_id}/{version_id}/{safe_name}")

        identity = self._measured(
            timeline, "identity_generation", "Generate checksum, asset ID, version ID, and object key",
            create_identity,
            lambda value: {"checksum": value.checksum, "asset_id": value.asset_id, "version_id": value.version_id},
        )
        report("store_original", 34, 100, "Storing original in MinIO")
        self._measured(
            timeline, "store_original", "Store the immutable original object in MinIO",
            lambda: self.file_store.put_at(identity.original_key, extracted.original_bytes, extracted.original_content_type),
            {"object_key": identity.original_key, "bytes": len(extracted.original_bytes)},
        )
        return identity

    def chunk(
        self, strategy: ChunkingStrategy, extracted: PrimaryExtraction, identity: AssetIdentity,
        databases: tuple[str, ...], payload: dict, progress=None, timeline=None,
    ) -> list[MetadataUnit]:
        report = progress or (lambda _stage, _current, _total, _detail: None)
        report("chunking", 42, 100, f"Applying {strategy.value.replace('_', ' ')} chunking")
        units = self._measured(
            timeline, "chunking", f"Create chunks with the {strategy.value} strategy",
            lambda: self.chunking.extract(strategy, extracted, identity.asset_id, identity.version_id, databases, payload),
            lambda value: {"chunking_strategy": strategy.value, "databases": list(databases), "units": len(value)},
        )
        report("chunking", 58, 100, f"Created {len(units)} chunks")
        return units

    def persist(
        self, payload: dict, extracted: PrimaryExtraction, identity: AssetIdentity, strategy: ChunkingStrategy | str,
        databases: tuple[str, ...], units: list[MetadataUnit], progress=None, timeline=None,
    ) -> dict:
        report = progress or (lambda _stage, _current, _total, _detail: None)
        asset_id, version_id, original_key = identity.asset_id, identity.version_id, identity.original_key
        # A test bench splitter (for example markdown_header) is not a ChunkingStrategy member.
        strategy_name = strategy.value if isinstance(strategy, ChunkingStrategy) else str(strategy)
        manifest = self._measured(
            timeline, "manifest_generation", "Build the canonical manifest in memory",
            lambda: CanonicalManifest(
                asset_id=asset_id,
                version_id=version_id,
                chunking_strategy=strategy_name,
                name=extracted.name,
                source={
                    "minio_bucket": self.file_store.bucket,
                    "minio_key": original_key,
                    "version": version_id,
                    "checksum": identity.checksum,
                    "content_type": extracted.original_content_type,
                    "original_filename": extracted.original_filename,
                },
                security={
                    "tenant_id": str(payload.get("tenant_id") or "default"),
                    "acl": [str(item) for item in (payload.get("acl") or [])],
                },
                extraction={
                    "extractor": EXTRACTION_VERSION,
                    "extracted_at": utc_now(),
                    "primary_sources": len(extracted.sources),
                    "chunking_strategy": strategy_name,
                    "databases": list(databases),
                    "user_selected_strategy": True,
                },
                units=units,
            ),
            {"units": len(units), "extractor": EXTRACTION_VERSION},
        )
        existing = self.metadata_store.asset(asset_id)
        try:
            report("persistence", 62, 100, "Writing detailed stores and metadata projections")
            self.metadata_store.persist(
                manifest,
                lambda stage, current, total, detail: report(
                    stage, 62 + round((current / max(1, total)) * 35), 100, detail
                ),
                timeline=timeline,
                settings=payload,
            )
        except Exception:
            if not existing:
                def cleanup():
                    try:
                        self.metadata_store.delete_asset(asset_id, [unit.unit_id for unit in units])
                    except Exception:
                        pass
                    self.file_store.delete(original_key)
                    manifest_key = str(manifest.source.get("manifest_key") or "")
                    if manifest_key:
                        self.file_store.delete(manifest_key)

                self._measured(
                    timeline, "rollback_cleanup", "Remove partial records after failed ingestion", cleanup,
                    {"asset_id": asset_id, "units": len(units)},
                )
            raise
        if existing:
            self._measured(
                timeline, "prune_previous_version", "Remove chunks left by an earlier ingestion of this asset",
                lambda: self.metadata_store.prune_asset(asset_id, [unit.unit_id for unit in units], list(databases)),
                {"asset_id": asset_id, "units": len(units)},
            )
        report("complete", 100, 100, f"Indexed {len(units)} units")
        return {
            "asset_id": asset_id,
            "version_id": version_id,
            "chunking_strategy": strategy_name,
            "databases": list(databases),
            "units": len(units),
            "manifest_key": manifest.source["manifest_key"],
            "original_key": original_key,
            "stores": sorted({store for unit in units for store in (set(unit.store_refs) or {unit.primary_store})}),
        }
