"""Observability: health, logs, executions, performance, and the record of every model call."""

from __future__ import annotations

import json
import time
from typing import Any

from application.parts import ApplicationParts
from config import app_version, endpoint_host
from storage import RuntimeStore


class ObservabilityUseCases(ApplicationParts):
    def health(self) -> dict:
        assets = self.metadata_store.assets()
        return {
            "ok": True,
            "version": app_version(),
            "assets": len(assets),
            "units": sum(int(asset.get("unit_count") or 0) for asset in assets),
            "sessions": len(self.runtime.sessions()),
            "model": self.llm.chat_model,
            "embedding_model": self.llm.embedding_model,
            "endpoints": {
                "chat": endpoint_host(self.llm.base_url),
                "embedding": endpoint_host(self.llm.embedding_base_url),
            },
            "llm_client": {
                **self.llm.cache_stats(),
                "embeddings": self.llm.embedding_status(),
            },
            "mcp": {"tools": ["retrieve_data", "ingest_data"], "url": self.mcp_url or "not started"},
            "services": self.services.status(),
            "metadata": {
                "vector": self.metadata_store.metadata_vectors.status(),
                "detail_vector": self.metadata_store.detail_vectors.status(),
                "embedding": self.metadata_embedder.status(),
            },
            "ingestion_scheduler": self.jobs.status(),
            "integrity": self.integrity.report.to_dict(),
        }

    def logs(self, scope: str = "all", **filters) -> list[dict]:
        stores = self._log_stores(scope)
        limit = max(1, min(int(filters.get("limit") or 500), 5000))
        scoped_filters = {**filters, "limit": limit}
        entries: list[dict] = []
        for store_scope, store in stores:
            entries.extend({**item, "scope": store_scope} for item in store.logs(**scoped_filters))
        entries.sort(key=lambda item: (float(item.get("timestamp") or 0), int(item.get("id") or 0)), reverse=True)
        return entries[:limit]

    def log_facets(self, scope: str = "all") -> dict:
        combined: dict[str, Any] = {
            "categories": set(), "subcategories": {}, "components": set(),
            "sources": set(), "targets": set(), "statuses": set(),
        }
        for _, store in self._log_stores(scope):
            facets = store.log_facets()
            combined["categories"].update(facets.get("categories") or [])
            combined["components"].update(facets.get("components") or [])
            combined["sources"].update(facets.get("sources") or [])
            combined["targets"].update(facets.get("targets") or [])
            combined["statuses"].update(facets.get("statuses") or [])
            for category, values in (facets.get("subcategories") or {}).items():
                combined["subcategories"].setdefault(category, set()).update(values)
        return {
            "categories": sorted(combined["categories"]),
            "subcategories": {
                category: sorted(values)
                for category, values in sorted(combined["subcategories"].items())
            },
            "components": sorted(combined["components"]),
            "sources": sorted(combined["sources"]),
            "targets": sorted(combined["targets"]),
            "statuses": sorted(combined["statuses"]),
            "scopes": [name for name, _ in self._log_stores(scope)],
        }

    def log_entry(self, log_id: int, scope: str = "main") -> dict:
        stores = dict(self._log_stores(scope))
        selected = stores.get(scope)
        if selected is None:
            raise ValueError("A specific log scope is required.")
        return {**selected.log_entry(log_id), "scope": scope}

    def _log_stores(self, scope: str) -> list[tuple[str, RuntimeStore]]:
        normalized = str(scope or "all").strip().lower()
        stores = {"main": self.runtime}  # the test bench keeps its own logs in its own service
        if normalized == "all":
            return list(stores.items())
        if normalized not in stores:
            raise ValueError("Log scope must be all or main.")
        return [(normalized, stores[normalized])]

    def performance(self, window_minutes: int = 60) -> dict:
        return self.runtime.performance_summary(window_minutes)

    def executions(self, kind: str, limit: int = 200, **filters) -> list[dict]:
        return self.runtime.executions(kind, limit, **filters)

    def execution(self, execution_id: str) -> dict:
        return self.runtime.execution(execution_id)

    def llm_status(self) -> dict:
        return self.llm.status()

    def _record_llm_event(self, event: dict) -> None:
        operation = str(event.get("operation") or "model_call")
        status = str(event.get("status") or "success")
        context = dict(event)
        duration = float(context.get("duration_ms", 0.0) or 0.0)
        interaction_id = str(
            event.get("request_id") or f"llm_{time.time_ns()}"
        )
        self.runtime.log_interaction(
            category="llm",
            subcategory=operation,
            source_component="application",
            target_component="lmstudio",
            event=operation,
            message=f"{event.get('model')} {operation} {status}",
            duration_ms=duration,
            status=status,
            context=context,
            interaction_id=interaction_id,
        )
        compact = {
            "model": event.get("model"), "request_id": event.get("request_id"),
            "usage": event.get("usage") or {}, "cache_hit": event.get("cache_hit"),
            "input_characters": len(json.dumps(event.get("input"), ensure_ascii=False, default=str)),
            "output_characters": len(json.dumps(event.get("output"), ensure_ascii=False, default=str)),
        }
        self.runtime.record_timing(
            "llm",
            operation,
            duration,
            status=status,
            metadata=compact,
            category="llm",
            subcategory=operation,
            source_component="application",
            target_component="lmstudio",
            interaction_id=interaction_id,
            mirror_log=False,
        )
