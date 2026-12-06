"""Retrieval stages that the retrieval graph runs: branch search, metadata, unit reading, and detail fallback."""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from domain.retrieval import RetrievedUnit
from llm.usage import bind_context
from retrieval.plan import RetrievalPlan
from retrieval.query_transform import QuerySet
from storage import MetadataStore


class MetadataFirstRetriever:
    """Level 0 metadata -> Level 1 exact store references -> Level 2 micro query."""

    MICRO_MARKERS = re.compile(
        r"(?i)\b(count|total|average|mean|sum|minimum|maximum|exact|specific|which line|depends|dependency|calls|references|why)\b"
    )

    def __init__(self, store: MetadataStore, timing: Callable | None = None) -> None:
        self.store = store
        self.timing = timing

    # -- public stages for the retrieval graph -------------------------------

    def branch_search(self, query_set: QuerySet, plan: RetrievalPlan, limit: int) -> list[dict]:
        """Runs each selected branch in parallel. Each branch returns a ranked list."""
        jobs: list[tuple[str, str, Callable[[str, int], list[dict]]]] = []
        metadata_searchers: dict[str, Callable[[str, int], list[dict]]] = {
            "vector": self.store.metadata_vectors.search,
            "graph": self.store.search_graph_metadata,
            "sql": self.store.search_sql_metadata,
        }
        content_searchers: dict[str, Callable[[str, int], list[dict]]] = {
            "vector": self.store.search_content_vector,
            "graph": self.store.search_content_graph,
            "sql": self.store.search_content_sql,
        }
        scopes = ("metadata", "content") if plan.search_scope == "hybrid" else (plan.search_scope,)
        for scope in scopes:
            searchers = metadata_searchers if scope == "metadata" else content_searchers
            for database in plan.databases:
                queries = query_set.dense if database == "vector" else query_set.lexical
                for index, text in enumerate(queries):
                    name = f"{scope}_{database}" if index == 0 else f"{scope}_{database}_{index + 1}"
                    jobs.append((name, text, searchers[database]))
        branch_limit = max(limit * 2, 20)

        def run(job: tuple[str, str, Callable[[str, int], list[dict]]]) -> dict:
            name, text, search = job
            started = time.perf_counter()
            try:
                results = search(text, branch_limit)
                status, error = "success", ""
            except Exception as exc:  # noqa: BLE001 - one failing branch must not stop the others
                results, status, error = [], "error", str(exc)[:500]
            return {"name": name, "query": text, "results": results, "status": status, "error": error,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3)}

        if not jobs:
            return []
        with ThreadPoolExecutor(max_workers=min(8, len(jobs)), thread_name_prefix="nimbus-branch") as pool:
            return list(pool.map(bind_context(run), jobs))

    def attach_metadata(self, candidates: list[dict], limit: int) -> list[dict]:
        """Adds PostgreSQL metadata to candidates that came only from content branches."""
        pool = candidates[: max(limit, 1)]
        missing = [str(item["unit_id"]) for item in pool if not item.get("store_refs")]
        known = self.store.metadata_for_units(missing) if missing else {}
        result = []
        for item in pool:
            if item.get("store_refs"):
                result.append(item)
            elif item["unit_id"] in known:
                result.append({**known[item["unit_id"]], **{k: v for k, v in item.items() if v not in (None, "")}})
        return result

    def read_units(self, selected: list[dict], plan: RetrievalPlan) -> list[RetrievedUnit]:
        """Fetches details through store references, then widens the context when the plan asks for it."""
        contents = self._contents(selected, plan.databases)
        if plan.context_expansion != "none":
            contents = self._expand_context(selected, contents, plan)
        assets: dict[str, dict] = {}
        return [self._unit(item, content, assets) for item, content in zip(selected, contents) if content]

    def detail_fallback(
        self, query: str, selected: list[dict], units: list[RetrievedUnit], plan: RetrievalPlan,
    ) -> tuple[list[RetrievedUnit], bool]:
        """Queries the detail stores when the query asks for an exact detail, or nothing was found."""
        if units and not self.MICRO_MARKERS.search(query):
            return units, False
        micro = self._micro_query(query, selected, databases=plan.databases)
        return deduplicate_units([*micro, *units])[:plan.top_k], True

    # -- private stages ------------------------------------------------------

    def _contents(self, selected: list[dict], databases: tuple[str, ...]) -> list[str]:
        def content(item: dict) -> str:
            known = str(item.get("content") or "")
            return known or self.store.fetch_detail(item, max_rows=100, databases=databases)

        if len(selected) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(selected)), thread_name_prefix="nimbus-retrieval") as pool:
                return list(pool.map(bind_context(content), selected))
        return [content(item) for item in selected]

    def _expand_context(self, selected: list[dict], contents: list[str], plan: RetrievalPlan) -> list[str]:
        started = time.perf_counter()
        status, error, added = "success", "", 0
        expanded = list(contents)
        try:
            linked = self.store.related_units([str(item.get("unit_id")) for item in selected], plan.context_expansion)
            for index, item in enumerate(selected):
                related = linked.get(str(item.get("unit_id")), [])
                if not related or not contents[index]:
                    continue
                before = [self.store.fetch_detail(unit, databases=plan.databases) for unit in related if unit.get("before")]
                after = [self.store.fetch_detail(unit, databases=plan.databases) for unit in related if not unit.get("before")]
                if plan.context_expansion == "parent":
                    parents = [text for text in after if text]
                    if parents:
                        expanded[index] = f"{contents[index]}\n\n[Parent context]\n" + "\n\n".join(parents)
                        added += len(parents)
                else:
                    parts = [*(text for text in before if text), contents[index], *(text for text in after if text)]
                    added += len(parts) - 1
                    expanded[index] = "\n\n".join(parts)
        except Exception as exc:  # noqa: BLE001 - context expansion is optional and fails open
            status, error, expanded = "fallback", str(exc)[:500], list(contents)
        if self.timing:
            self.timing(
                "retrieval", "context_expansion", round((time.perf_counter() - started) * 1000, 3), status=status,
                metadata={"expansion": plan.context_expansion, "units": len(selected), "added": added, "error": error},
            )
        return expanded

    def _micro_query(
        self,
        query: str,
        metadata: list[dict],
        *,
        databases: tuple[str, ...] | list[str] | None = None,
    ) -> list[RetrievedUnit]:
        selected = set(databases or ("vector", "graph", "sql"))
        result = []
        for item in metadata:
            unit_id = str(item.get("unit_id") or "")
            refs = item.get("store_refs") or {}
            parts: list[str] = []
            if "sql" in selected and refs.get("sql"):
                content = self.store.search_sql_rows(unit_id, query, max_rows=250)
                if content:
                    parts.append(f"[SQL detail query]\n{content}")
            if "graph" in selected and refs.get("graph"):
                content = "\n\n".join(
                    part
                    for part in (
                        self.store.fetch_detail(neighbor, databases=("graph",))
                        for neighbor in self.store.graph_expand([unit_id], 8)
                    )
                    if part
                )
                if content:
                    parts.append(f"[Graph relationship query]\n{content}")
            if "vector" in selected and refs.get("vector"):
                try:
                    hits = self.store.detail_vectors.search(query, 5, {"asset_id": item.get("asset_id")})
                    content = "\n\n".join(str(hit.get("content") or "") for hit in hits if hit.get("content"))
                    if content:
                        parts.append(f"[Vector detail query]\n{content}")
                except Exception:
                    pass
            if parts:
                result.append(self._unit(item, "\n\n".join(parts)))
        return result

    def _unit(self, metadata: dict, text: str, assets: dict[str, dict] | None = None) -> RetrievedUnit:
        asset_id = str(metadata.get("asset_id") or "")
        cache = assets if assets is not None else {}
        if asset_id not in cache:
            cache[asset_id] = self.store.asset(asset_id) or {}
        asset = cache[asset_id]
        title = str(metadata.get("title") or metadata.get("unit_type") or "Unit")
        return RetrievedUnit(
            unit_id=str(metadata.get("unit_id") or ""),
            asset_id=str(metadata.get("asset_id") or ""),
            asset_name=str(asset.get("name") or title),
            chunking_strategy=str(metadata.get("chunking_strategy") or asset.get("chunking_strategy") or ""),
            unit_type=str(metadata.get("unit_type") or "unit"),
            title=title,
            text=f"[{metadata.get('unit_type', 'unit')}: {title}]\nMetadata summary: {metadata.get('summary', '')}\n\n{text}",
            score=float(
                metadata["rerank_score"]
                if "rerank_score" in metadata
                else metadata.get("score") or 0.5
            ),
        )


def deduplicate_units(items: list[RetrievedUnit]) -> list[RetrievedUnit]:
    seen: set[str] = set()
    result = []
    for item in items:
        if item.unit_id not in seen:
            seen.add(item.unit_id)
            result.append(item)
    return result
