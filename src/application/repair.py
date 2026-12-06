"""Repair: an asset whose manifest is lost is ingested again from its stored original."""

from __future__ import annotations

import base64
import threading
import time
from typing import Callable

from application.integrity import MANIFEST_MISSING, ORIGINAL_MISSING, IntegrityReport
from application.parts import ApplicationParts


class RepairUseCases(ApplicationParts):
    queue_ingest: Callable[[dict], int]

    def _repair_from_originals(self, report: IntegrityReport) -> list[int]:
        """An asset whose manifest is lost but whose original is stored is ingested again from that original.

        The job holds only the asset id and reads the original when it runs, so a deleted asset is never brought back.
        The asset id comes from the name and the checksum, so the new ingestion replaces the same asset.
        """
        missing_original = {issue.asset_id for issue in report.issues if issue.problem == ORIGINAL_MISSING}
        wanted = [issue.asset_id for issue in report.issues
                  if issue.plane == "main" and issue.problem == MANIFEST_MISSING and issue.asset_id not in missing_original]
        jobs: list[int] = []
        restored = 0
        try:
            # A PostgreSQL copy restores the manifest without a job. It writes no vectors, so it is safe while
            # an adopted embedding waits for a re-index.
            remaining: list[str] = []
            for asset_id in wanted:
                try:
                    if self.metadata_store.restore_manifest(asset_id):
                        restored += 1
                        self.runtime.log("warning", "integrity", "manifest_restored",
                                         "The manifest was missing from MinIO; restored it from the PostgreSQL copy",
                                         context={"asset_id": asset_id})
                        continue
                except Exception as exc:  # noqa: BLE001 - fall back to ingesting again
                    self.runtime.log("warning", "integrity", "manifest_restore_failed", str(exc),
                                     context={"asset_id": asset_id})
                remaining.append(asset_id)
            if remaining and self.pipeline.status([]).get("embedding_pending"):
                # A repair now would write vectors from the adopted model into the old index. Re-index assets first.
                self.runtime.log("warning", "integrity", "repair_deferred",
                                 "Lost manifests found, but the adopted pipeline waits for a re-index. Press Re-index assets.",
                                 context={"assets": remaining[:50]})
                return jobs
            for asset_id in remaining:
                try:
                    asset = self.metadata_store.asset(asset_id)
                    if not asset:
                        continue
                    job_id = self.queue_ingest({
                        "repair_asset_id": asset_id,
                        "name": asset.get("name") or asset_id,
                        "chunking_strategy": asset.get("chunking_strategy") or "recursive",
                        "databases": list(asset.get("databases") or ["vector"]),
                    })
                except Exception as exc:  # noqa: BLE001 - one asset's failure must not stop the others
                    self.runtime.log("warning", "integrity", "repair_not_queued", str(exc), context={"asset_id": asset_id})
                    continue
                jobs.append(job_id)
                self.runtime.log("warning", "integrity", "repair_queued",
                                 f"The manifest of {asset.get('name')} was missing; ingesting it again from its stored original",
                                 context={"asset_id": asset_id, "job_id": job_id})
        finally:
            if jobs or restored:
                threading.Thread(target=self._recheck_after, args=(jobs,), name="nimbus-integrity-recheck", daemon=True).start()
        return jobs

    def _repair_payload(self, payload: dict) -> dict | None:
        """Builds the ingestion request of a repair job from the stored original, when the job runs."""
        asset_id = str(payload["repair_asset_id"])
        asset = self.metadata_store.asset(asset_id)
        original = self.metadata_store.original_for_asset(asset_id) if asset else None
        if not asset or not original:
            return None
        raw, content_type = original
        request = {key: value for key, value in payload.items() if key != "repair_asset_id"}
        request.update({
            "name": asset.get("name") or asset_id,
            "source_name": asset.get("original_filename") or asset.get("name") or asset_id,
            "mime_type": content_type,
            "file_data": base64.b64encode(raw).decode("ascii"),
        })
        return request

    def _recheck_after(self, job_ids: list[int], timeout_s: float = 1800.0, poll_s: float = 2.0) -> None:
        """When the repair jobs end, check integrity once more, so the asset list shows the result."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            states = [str((self.jobs.job(job_id) or {}).get("status") or "") for job_id in job_ids]
            if all(state not in {"queued", "running"} for state in states):
                break
            time.sleep(poll_s)
        self.integrity.run(notify=False)

    def start_integrity_check(self) -> None:
        """Check every registered asset once, in the background."""
        threading.Thread(target=self._backfill_then_check, name="nimbus-integrity-start", daemon=True).start()

    def _backfill_then_check(self) -> None:
        """Give each asset a PostgreSQL manifest copy, then run the check. A backfill failure never blocks the check."""
        try:
            copied = self.metadata_store.backfill_manifest_copies()
            self.runtime.log("info", "integrity", "manifest_backfill",
                             f"Copied {copied} manifest(s) from MinIO to PostgreSQL", context={"copied": copied})
        except Exception as exc:  # noqa: BLE001 - start must not wait on the backfill
            self.runtime.log("warning", "integrity", "manifest_backfill_failed", f"{type(exc).__name__}: {exc}")
        self.integrity.run()
