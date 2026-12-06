"""Assets: ingestion jobs, the adopted pipeline, and the stored manifests, originals, and history of assets."""

from __future__ import annotations

import os
from typing import Callable

from application.jobs import Busy, JobQueue
from application.parts import ApplicationParts
from config import env_int
from domain.metadata import ChunkingStrategy, StorageTarget
from storage import ObjectNotFound

MISSING_MANIFEST_MESSAGE = (
    "The manifest for this asset is missing from both MinIO and PostgreSQL. "
    "Nimbus re-ingests it from its stored original at the next start; if the original is gone too, delete the asset."
)


class AssetUseCases(ApplicationParts):
    _repair_payload: Callable[[dict], dict | None]

    def chunking_strategies(self) -> list[dict]:
        return [
            {"id": "fixed_size", "label": "Fixed-size chunks", "best_for": "Generic documents, quick baseline", "trade_off": "Can split ideas unnaturally"},
            {"id": "sentence", "label": "Sentence-based", "best_for": "Clean prose", "trade_off": "Chunk sizes vary"},
            {"id": "paragraph", "label": "Paragraph-based", "best_for": "Articles, reports, stories", "trade_off": "Long paragraphs may be too large"},
            {"id": "recursive", "label": "Recursive chunking", "best_for": "General-purpose RAG", "trade_off": "More tuning required"},
            {"id": "semantic", "label": "Semantic chunking", "best_for": "Topic-heavy documents, conversations", "trade_off": "Higher embedding cost"},
            {"id": "structure_aware", "label": "Structure-aware chunking", "best_for": "Documents, code, stories", "trade_off": "Requires reliable parsing"},
            {"id": "sliding_window", "label": "Sliding-window chunking", "best_for": "Dense context where boundaries matter", "trade_off": "Creates duplication"},
            {"id": "parent_child", "label": "Parent-child chunking", "best_for": "Precise retrieval with broader context", "trade_off": "More storage and retrieval logic"},
            {"id": "agentic", "label": "Agentic chunking", "best_for": "Complex mixed documents", "trade_off": "Expensive and less deterministic"},
            {"id": "query_aware", "label": "Query-aware chunking", "best_for": "Known query patterns", "trade_off": "Poor fit for unexpected questions"},
            {"id": "no_chunking", "label": "No chunking", "best_for": "Small atomic inputs", "trade_off": "Large inputs reduce retrieval precision"},
        ]

    def pipeline_status(self) -> dict:
        bench_host = os.environ.get("BENCH_HOST") or "127.0.0.1"
        return {**self.pipeline.status(self.metadata_store.assets()),
                "bench_url": f"http://{bench_host}:{env_int('BENCH_PORT', 8102)}"}

    def adopt_pipeline(self, payload: dict) -> dict:
        self.pipeline.adopt(payload, self.metadata_store.assets())
        self.runtime.log("info", "pipeline", "adopted", "A test bench pipeline was adopted")
        return self.pipeline_status()

    def reindex_assets(self) -> dict:
        """Queues every stale app asset again from its stored original with the adopted pipeline."""
        self.pipeline.prepare_reindex()
        status = self.pipeline_status()
        assets = {str(asset["asset_id"]): asset for asset in self.metadata_store.assets()}
        jobs: list[int] = []
        skipped: list[str] = []
        for item in status["stale_assets"]:
            request = self.pipeline.reindex_payload(assets[str(item["asset_id"])])
            if request is None:
                skipped.append(str(item.get("name") or item["asset_id"]))
                continue
            try:
                jobs.append(self.queue_ingest(request))
            except (RuntimeError, ValueError) as exc:  # a full queue or an asset already queued
                self.runtime.log("warning", "pipeline", "reindex_stopped", str(exc))
                skipped.append(str(item.get("name") or item["asset_id"]))
        return {"queued": len(jobs), "job_ids": jobs, "skipped": skipped}

    def queue_ingest(self, payload: dict) -> int:
        if self.pipeline.active:
            payload = self.pipeline.ingestion_defaults(payload)
        ChunkingStrategy.parse(payload.get("chunking_strategy"))
        StorageTarget.parse_many(payload.get("databases"))
        settings = self.runtime.settings()["ingestion"]
        payload = dict(payload)
        payload.setdefault("ocr_enabled", bool(settings.get("ocr_enabled", True)))
        payload.setdefault("whisper_model", str(settings.get("whisper_model") or "base"))
        payload.setdefault("max_file_bytes", int(settings.get("max_file_mb", 220)) * 1024 * 1024)
        payload.setdefault("extraction_workers", int(settings.get("extraction_workers", 8)))
        for name in (
            "whisper_language", "tesseract_language", "extract_embedded_drawings",
            "max_embedded_drawings", "fixed_size_words", "sentence_max_words",
            "paragraph_max_words", "recursive_max_words", "semantic_similarity_threshold",
            "semantic_max_words", "structure_max_words", "sliding_window_words",
            "sliding_window_overlap", "parent_chunk_words", "child_chunk_words",
            "agentic_max_chunks", "query_aware_max_words", "storage_writer_concurrency",
            "contextual_chunk_headers",
        ):
            payload.setdefault(name, settings.get(name))
        return self.jobs.queue(
            "ingest",
            str(payload.get("name") or payload.get("path") or "Asset"),
            self._ingest_job,
            payload,
            resource_key=JobQueue.ingestion_resource_key(payload),
        )

    def _ingest_tool(self, payload: dict) -> dict:
        job_id = self.queue_ingest(payload)
        return {
            "status": "queued",
            "job_id": job_id,
            "chunking_strategy": payload.get("chunking_strategy"),
            "databases": payload.get("databases"),
            "name": payload.get("name") or payload.get("path") or "Pasted text",
            "message": "Ingestion was queued. Use the ingestion dashboard for its timed stage timeline.",
        }

    def _ingest_job(self, payload: dict, job_id: int) -> dict:
        if payload.get("repair_asset_id"):
            repaired = self._repair_payload(payload)
            if repaired is None:
                self.runtime.log("info", "integrity", "repair_skipped",
                                 "The asset or its original is gone, so the repair was skipped",
                                 context={"asset_id": payload["repair_asset_id"]}, job_id=job_id)
                return {"asset_id": payload["repair_asset_id"], "skipped": "The asset or its original is gone."}
            payload = repaired
        label = str(payload.get("name") or payload.get("path") or "Asset")
        execution_id = self.runtime.start_execution(
            "ingestion", label, job_id=job_id,
            metadata={
                "chunking_strategy": payload.get("chunking_strategy"),
                "databases": payload.get("databases"), "source": "job",
            },
        )
        try:
            result = self.pipeline.ingest(
                payload,
                lambda stage, current, total, detail: self.jobs.progress(job_id, stage, current, total, detail),
                timeline=lambda name, duration_ms, **values: self.runtime.record_execution_step(
                    execution_id, "ingestion", name, duration_ms, **values
                ),
            )
        except Exception as exc:
            self.runtime.complete_execution(
                execution_id, status="failed",
                summary={"error": str(exc), "chunking_strategy": payload.get("chunking_strategy")},
            )
            raise
        self.runtime.complete_execution(
            execution_id, subject_id=result["asset_id"],
            summary={
                "asset_id": result["asset_id"], "version_id": result["version_id"],
                "chunking_strategy": result["chunking_strategy"], "databases": result["databases"],
                "units": result["units"], "stores": result["stores"],
            },
        )
        return {**result, "execution_id": execution_id}

    def assets(self) -> list[dict]:
        report = self.integrity.report
        return [
            {**asset, "integrity": report.problems_for("main", str(asset.get("asset_id") or ""))}
            for asset in self.metadata_store.assets()
        ]

    def _stored_manifest(self, asset_id: str) -> dict | None:
        try:
            return self.metadata_store.manifest(asset_id)
        except ObjectNotFound as error:
            raise ValueError(MISSING_MANIFEST_MESSAGE) from error

    def asset_manifest(self, asset_id: str) -> dict:
        manifest = self._stored_manifest(asset_id)
        if manifest is None:
            raise ValueError("Asset not found.")
        return manifest

    def asset_history(self, asset_id: str) -> dict:
        asset = self.metadata_store.asset(asset_id)
        manifest = self._stored_manifest(asset_id)
        if not asset or not manifest:
            raise ValueError("Asset not found.")
        histories = []
        for job in reversed(self.runtime.jobs(1000)):
            if (job.get("result") or {}).get("asset_id") != asset_id:
                continue
            histories.append({
                "job": job,
                "events": list(reversed(self.runtime.logs(limit=5000, job_id=int(job["id"])))),
            })
        return {
            "asset": asset,
            "ingestion": manifest.get("extraction") or {},
            "source": manifest.get("source") or {},
            "history": histories,
        }

    def asset_original(self, asset_id: str):
        asset = self.metadata_store.asset(asset_id)
        original = self.metadata_store.original_for_asset(asset_id) if asset else None
        if not asset or not original:
            raise ValueError("Original asset not found.")
        data, content_type = original
        return data, content_type, str(asset.get("name") or asset_id)

    def delete_asset(self, asset_id: str) -> None:
        asset = self.metadata_store.asset(asset_id)
        if not asset:
            raise ValueError("Asset not found.")
        # The objects go first: if a delete fails, the registry row stays, so the integrity check still sees the asset.
        self.file_store.delete(str(asset["original_key"]))
        self.file_store.delete(str(asset["manifest_key"]))
        self.metadata_store.delete_asset(asset_id)
        self.pipeline.invalidate(asset_id)
        self.runtime.log("info", "assets", "deleted", f"Deleted {asset.get('name')}", context={"asset_id": asset_id})

    def reset_all(self) -> dict:
        jobs = self.jobs.status()
        if jobs["active"] or jobs["queued"]:
            raise Busy("Ingestion jobs are still running. Wait for them to finish, then reset again.")
        result = self.metadata_store.clear_all()
        self.runtime.clear_operational_data()
        self.pipeline.invalidate()
        return result

    def extract_image_source_text(self, document_name: str, image_data: str, mime_type: str) -> str:
        data_url = f"data:{mime_type};base64,{image_data}"
        return self.llm.chat(
            [
                {
                    "role": "system",
                    "content": self.prompts.system(
                        "ingestion/document_vision/source_extraction_system"
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": self.prompts.render(
                                "ingestion/document_vision/source_extraction_request",
                                document_name=document_name,
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
            max_tokens=4000,
            model=self.image_model,
            temperature=float(self.runtime.settings()["generation"].get("response_temperature", 0.6)),
        )
