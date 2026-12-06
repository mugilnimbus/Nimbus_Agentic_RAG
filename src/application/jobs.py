"""Bounded, configurable ingestion workers backed by RuntimeStore SQLite."""

from __future__ import annotations

import hashlib
import queue as queue_module
import threading
from collections.abc import Callable
from pathlib import Path

from storage import RuntimeStore


class Busy(ValueError):
    """The request is valid, but the app is busy. The HTTP API answers 409."""


class JobQueue:
    """Run ingestion jobs concurrently without creating an unbounded thread set."""

    def __init__(
        self,
        store: RuntimeStore,
        max_workers: int = 4,
        max_queued: int = 100,
    ) -> None:
        self.store = store
        self._queue: queue_module.Queue = queue_module.Queue()
        self._condition = threading.Condition()
        self._workers: list[threading.Thread] = []
        self._max_workers = 0
        self._max_queued = 0
        self._queued = 0
        self._active = 0
        self._reserved_resources: set[str] = set()
        self.configure(max_workers=max_workers, max_queued=max_queued)

    def configure(self, *, max_workers: int, max_queued: int) -> dict:
        workers = max(1, min(int(max_workers), 32))
        queued = max(1, min(int(max_queued), 10000))
        with self._condition:
            self._max_workers = workers
            self._max_queued = queued
            while len(self._workers) < workers:
                index = len(self._workers)
                thread = threading.Thread(
                    target=self._worker,
                    args=(index,),
                    name=f"nimbus-ingestion-worker-{index + 1}",
                    daemon=True,
                )
                self._workers.append(thread)
                thread.start()
            self._condition.notify_all()
            return self.status()

    def queue(
        self,
        job_type: str,
        detail: str,
        function: Callable,
        argument,
        *,
        resource_key: str = "",
    ) -> int:
        key = str(resource_key or "").strip()
        with self._condition:
            if self._queued >= self._max_queued:
                raise Busy(
                    f"The ingestion queue is full ({self._max_queued} waiting jobs). Wait for jobs to finish, then try again."
                )
            if key and key in self._reserved_resources:
                raise Busy("This source is already queued or being ingested.")
            if key:
                self._reserved_resources.add(key)
            self._queued += 1
        try:
            job_id = self.store.create_job(job_type, detail)
            self.store.log(
                "info",
                "jobs",
                "queued",
                detail,
                context={"scheduler": self.status()},
                job_id=job_id,
            )
            self._queue.put((job_id, function, argument, key))
            return job_id
        except Exception:
            with self._condition:
                self._queued = max(0, self._queued - 1)
                self._reserved_resources.discard(key)
                self._condition.notify_all()
            raise

    def progress(
        self,
        job_id: int,
        stage: str,
        current: int,
        total: int,
        detail: str,
    ) -> None:
        self.store.update_job(
            job_id,
            "running",
            stage=stage,
            detail=detail,
            progress_current=current,
            progress_total=total,
        )
        self.store.log(
            "info",
            "ingestion",
            stage,
            detail,
            context={"current": current, "total": total},
            job_id=job_id,
        )

    def jobs(self, limit: int = 100) -> list[dict]:
        return self.store.jobs(limit)

    def job(self, job_id: int) -> dict:
        return self.store.job(job_id)

    def status(self) -> dict:
        with self._condition:
            return {
                "max_workers": self._max_workers,
                "max_queued": self._max_queued,
                "active": self._active,
                "queued": self._queued,
                "reserved_sources": len(self._reserved_resources),
            }

    @staticmethod
    def ingestion_resource_key(argument: object) -> str:
        values = argument if isinstance(argument, dict) else {}
        if values.get("repair_asset_id"):
            return f"repair:{values['repair_asset_id']}"
        source_path = str(values.get("path") or "").strip().strip('"')
        if source_path:
            try:
                normalized = str(Path(source_path).expanduser().resolve()).casefold()
            except OSError:
                normalized = source_path.casefold()
            return f"path:{normalized}"
        for key in ("file_data", "text"):
            source = str(values.get(key) or "")
            if source:
                digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
                return f"{key}:{digest}"
        return ""

    def _worker(self, index: int) -> None:
        while True:
            with self._condition:
                while index >= self._max_workers:
                    self._condition.wait()
            job_id, function, argument, resource_key = self._queue.get()
            with self._condition:
                while index >= self._max_workers:
                    self._condition.wait()
                self._queued = max(0, self._queued - 1)
                self._active += 1
            try:
                self._run(job_id, function, argument)
            finally:
                with self._condition:
                    self._active = max(0, self._active - 1)
                    self._reserved_resources.discard(resource_key)
                    self._condition.notify_all()
                self._queue.task_done()

    def _run(self, job_id: int, function: Callable, argument) -> None:
        try:
            self.progress(job_id, "starting", 0, 100, "Starting ingestion")
            result = function(argument, job_id)
            self.store.update_job(
                job_id,
                "complete",
                stage="complete",
                detail="Ingestion complete",
                result=result,
                progress_current=100,
                progress_total=100,
            )
            self.store.log(
                "info",
                "ingestion",
                "complete",
                "Ingestion complete",
                context=result,
                job_id=job_id,
            )
        except Exception as exc:
            self.store.update_job(job_id, "failed", stage="failed", error=str(exc))
            self.store.log(
                "error",
                "ingestion",
                "failed",
                str(exc),
                context={"exception": type(exc).__name__},
                job_id=job_id,
            )
