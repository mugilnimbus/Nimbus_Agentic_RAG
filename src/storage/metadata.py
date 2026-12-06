"""Persistence for canonical chunks and metadata projections in all three databases."""

from __future__ import annotations

import json
import hashlib
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Sequence

from psycopg.types.json import Jsonb

from chunking import search_tokens
from domain.metadata import CanonicalManifest, MetadataUnit
from storage.objects import FileStore, ObjectNotFound


RELATIONSHIP_TYPES = {
    "CONTAINS", "PART_OF", "PARENT_OF", "NEXT", "REFERENCES", "DEPENDS_ON", "CAUSES",
    "SOLVES", "DERIVED_FROM", "ASKS_ABOUT", "CALLS", "IMPORTS",
}


class ResilientMetadataEmbedder:
    """Use the configured embedding service, with an explicit local outage mode.

    The fallback is feature hashing (shared tokens map to shared dimensions), so
    metadata discovery remains usable during a model outage without downloading
    another model. It is an availability mechanism, not a semantic-model substitute.
    """

    def __init__(self, primary: Callable[[str], Sequence[float]], dimensions: int = 384) -> None:
        self.primary = primary
        self.dimensions = max(64, int(dimensions))
        self.fallback_enabled = os.environ.get("METADATA_EMBEDDING_FALLBACK", "1") not in {"0", "false", "False"}
        self.fallback_until = 0.0
        self.last_error = ""
        self.mode = "remote"
        self.locked_mode: str | None = None
        self.expected_dimension: int | None = None

    def __call__(self, text: str) -> Sequence[float]:
        if self.locked_mode == "feature-hash-fallback":
            self.mode = self.locked_mode
            return self.feature_hash(text)
        if time.monotonic() >= self.fallback_until:
            try:
                vector = self.primary(text)
                self.mode = "remote"
                self.last_error = ""
                self.locked_mode = self.mode
                return vector
            except Exception as exc:
                if not self.fallback_enabled or (
                    self.expected_dimension is not None and self.expected_dimension != self.dimensions
                ):
                    raise
                self.last_error = str(exc)
                self.fallback_until = time.monotonic() + 60.0
        self.mode = "feature-hash-fallback"
        self.locked_mode = self.mode
        return self.feature_hash(text)

    def lock_fallback(self) -> None:
        self.mode = "feature-hash-fallback"
        self.locked_mode = self.mode

    def set_expected_dimension(self, dimension: int | None) -> None:
        self.expected_dimension = int(dimension) if dimension else None
        if self.expected_dimension == self.dimensions:
            self.lock_fallback()

    def feature_hash(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = search_tokens(text)
        features = tokens + [f"{left}::{right}" for left, right in zip(tokens, tokens[1:])]
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            number = int.from_bytes(digest, "big")
            vector[number % self.dimensions] += -1.0 if (number >> 8) & 1 else 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_many(self, texts: Sequence[str]) -> list[Sequence[float]]:
        values = [str(text) for text in texts]
        if self.locked_mode == "feature-hash-fallback":
            self.mode = self.locked_mode
            return [self.feature_hash(text) for text in values]
        owner = getattr(self.primary, "__self__", None)
        batch_method = getattr(owner, "embed_texts", None)
        try:
            vectors = list(batch_method(values)) if batch_method else [self.primary(text) for text in values]
            self.mode = "remote"
            self.locked_mode = self.mode
            self.last_error = ""
            return vectors
        except Exception as exc:
            if not self.fallback_enabled or (
                self.expected_dimension is not None and self.expected_dimension != self.dimensions
            ):
                raise
            self.last_error = str(exc)
            self.mode = "feature-hash-fallback"
            self.locked_mode = self.mode
            return [self.feature_hash(text) for text in values]

    def status(self) -> dict:
        return {
            "mode": self.mode,
            "locked_mode": self.locked_mode,
            "fallback_enabled": self.fallback_enabled,
            "expected_dimension": self.expected_dimension,
            "last_error": self.last_error,
        }


CONTENT_STOPWORDS = frozenset({
    "an", "as", "at", "be", "by", "do", "if", "in", "is", "it", "of", "on", "or", "to", "we",
    "about", "after", "also", "and", "are", "does", "for", "from", "have", "how", "into",
    "its", "the", "that", "their", "there", "this", "was", "what", "when", "where", "which",
    "who", "why", "will", "with", "you", "your",
})


def content_query_tokens(query: str, limit: int = 16) -> list[str]:
    """Return safe alphanumeric search terms for the full-text engines."""
    terms: list[str] = []
    for token in search_tokens(query, 2):
        for part in re.findall(r"[a-z0-9]+", token):
            if len(part) >= 2 and part not in CONTENT_STOPWORDS and part not in terms:
                terms.append(part)
    return terms[:limit]


class QdrantProjection:
    def __init__(
        self,
        url: str,
        collection: str,
        embed_text: Callable[[str], Sequence[float]],
        interaction_sink: Callable[..., None] | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.collection = collection
        self.embed_text = embed_text
        self.interaction_sink = interaction_sink
        self._dimension: int | None = None
        self._collection_lock = threading.RLock()

    def point_id(self, unit_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"nimbus:{self.collection}:{unit_id}"))

    def upsert(self, items: list[tuple[str, str, dict]]) -> int:
        if not items:
            return 0
        texts = [vector_text for _unit_id, vector_text, _payload in items]
        embed_many = getattr(self.embed_text, "embed_many", None)
        vectors = list(embed_many(texts)) if embed_many else [self.embed_text(text) for text in texts]
        if len(vectors) != len(items):
            raise RuntimeError("Embedding provider returned the wrong number of vectors.")
        points = []
        for (unit_id, _vector_text, payload), raw_vector in zip(items, vectors):
            vector = list(raw_vector)
            self.ensure_collection(len(vector))
            points.append({"id": self.point_id(unit_id), "vector": vector, "payload": payload})
        for start in range(0, len(points), 128):
            self.request("PUT", f"/collections/{self.collection}/points?wait=true", {"points": points[start:start + 128]})
        return len(points)

    def search(self, query: str, limit: int, filters: dict[str, Any] | None = None) -> list[dict]:
        vector = list(self.embed_text(query))
        self.ensure_collection(len(vector))
        must = [{"key": key, "match": {"value": value}} for key, value in (filters or {}).items()]
        body: dict[str, Any] = {"vector": vector, "limit": max(1, min(int(limit), 100)), "with_payload": True}
        if must:
            body["filter"] = {"must": must}
        result = self.request("POST", f"/collections/{self.collection}/points/search", body)
        return [
            {"id": str(item.get("id") or ""), "score": float(item.get("score") or 0), **(item.get("payload") or {})}
            for item in result.get("result", [])
        ]

    def get(self, point_id: str) -> dict | None:
        try:
            result = self.request(
                "GET",
                f"/collections/{self.collection}/points/{point_id}",
                expected_http_statuses=(404,),
            )
        except RuntimeError as exc:
            if "HTTP 404" in str(exc):
                return None
            raise
        point = result.get("result") or {}
        return dict(point.get("payload") or {}) if point else None

    def payloads(self, batch_size: int = 256) -> list[dict]:
        """Read every payload without loading stored vectors."""
        result: list[dict] = []
        offset = None
        while True:
            body: dict[str, Any] = {
                "limit": max(1, min(int(batch_size), 1000)),
                "with_payload": True,
                "with_vector": False,
            }
            if offset is not None:
                body["offset"] = offset
            page = self.request("POST", f"/collections/{self.collection}/points/scroll", body)
            payload = page.get("result") or {}
            result.extend(dict(point.get("payload") or {}) for point in payload.get("points") or [])
            offset = payload.get("next_page_offset")
            if offset is None:
                return result

    def delete_asset(self, asset_id: str) -> None:
        try:
            self.request(
                "POST", f"/collections/{self.collection}/points/delete?wait=true",
                {"filter": {"must": [{"key": "asset_id", "match": {"value": asset_id}}]}},
                expected_http_statuses=(404,),
            )
        except RuntimeError as exc:
            if "HTTP 404" not in str(exc):
                raise

    def delete_asset_units_except(self, asset_id: str, keep_unit_ids: Sequence[str]) -> None:
        """Delete this asset's points whose unit ID is not in the keep list."""
        body: dict[str, Any] = {"filter": {"must": [{"key": "asset_id", "match": {"value": asset_id}}]}}
        if keep_unit_ids:
            body["filter"]["must_not"] = [{"key": "unit_id", "match": {"any": list(keep_unit_ids)}}]
        try:
            self.request(
                "POST", f"/collections/{self.collection}/points/delete?wait=true", body,
                expected_http_statuses=(404,),
            )
        except RuntimeError as exc:
            if "HTTP 404" not in str(exc):
                raise

    def clear(self) -> None:
        try:
            self.request(
                "DELETE",
                f"/collections/{self.collection}?timeout=60",
                expected_http_statuses=(404,),
            )
        except RuntimeError as exc:
            if "HTTP 404" not in str(exc):
                raise
        self._dimension = None

    def status(self) -> dict:
        try:
            result = self.request(
                "GET",
                f"/collections/{self.collection}",
                timeout=3,
                expected_http_statuses=(404,),
            ).get("result") or {}
            return {"status": "ready", "collection": self.collection, "points_count": int(result.get("points_count") or 0)}
        except Exception as exc:
            if "HTTP 404" in str(exc):
                return {"status": "empty", "collection": self.collection, "points_count": 0}
            return {"status": "unavailable", "collection": self.collection, "error": str(exc)}

    def existing_dimension(self) -> int | None:
        try:
            response = self.request(
                "GET",
                f"/collections/{self.collection}",
                timeout=3,
                expected_http_statuses=(404,),
            )
            vectors = response.get("result", {}).get("config", {}).get("params", {}).get("vectors", {})
            size = vectors.get("size") if isinstance(vectors, dict) else None
            return int(size) if size else None
        except Exception:
            return None

    def ensure_collection(self, dimension: int) -> None:
        with self._collection_lock:
            if self._dimension == dimension:
                return
            try:
                response = self.request(
                    "GET",
                    f"/collections/{self.collection}",
                    timeout=5,
                    expected_http_statuses=(404,),
                )
                config = response.get("result", {}).get("config", {}).get("params", {}).get("vectors", {})
                existing = config.get("size") if isinstance(config, dict) else None
                if existing and int(existing) != dimension:
                    raise RuntimeError(
                        f"Qdrant collection {self.collection!r} uses {existing} dimensions; current embedding uses {dimension}."
                    )
            except RuntimeError as exc:
                if "HTTP 404" not in str(exc):
                    raise
                try:
                    self.request(
                        "PUT",
                        f"/collections/{self.collection}",
                        {"vectors": {"size": dimension, "distance": "Cosine"}},
                    )
                except RuntimeError as create_exc:
                    # Another process may have won the create race. Verify the
                    # resulting collection instead of treating an idempotent
                    # ensure operation as a failed ingestion.
                    if "HTTP 409" not in str(create_exc):
                        raise
                    response = self.request(
                        "GET",
                        f"/collections/{self.collection}",
                        timeout=5,
                    )
                    config = response.get("result", {}).get("config", {}).get("params", {}).get("vectors", {})
                    existing = config.get("size") if isinstance(config, dict) else None
                    if not existing or int(existing) != dimension:
                        raise RuntimeError(
                            f"Qdrant collection {self.collection!r} was created concurrently with an incompatible dimension."
                        ) from create_exc
            self._dimension = dimension

    def request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        timeout: int = 120,
        expected_http_statuses: tuple[int, ...] = (),
    ) -> dict:
        started = time.perf_counter()
        status = "success"
        http_status: int | None = None
        request = urllib.request.Request(
            self.url + path,
            data=json.dumps(payload).encode("utf-8") if payload is not None else None,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                http_status = int(response.status)
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            http_status = int(exc.code)
            status = "success" if exc.code in expected_http_statuses else "error"
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Qdrant HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            status = "error"
            raise RuntimeError(f"Qdrant is unavailable at {self.url}.") from exc
        except Exception:
            status = "error"
            raise
        finally:
            if self.interaction_sink:
                try:
                    self.interaction_sink(
                        "qdrant",
                        f"{method.upper()} {path.split('?', 1)[0]}",
                        (time.perf_counter() - started) * 1000,
                        status,
                        {
                            "collection": self.collection,
                            "method": method.upper(),
                            "path": path.split("?", 1)[0],
                            "http_status": http_status,
                            "payload_keys": sorted(payload) if isinstance(payload, dict) else [],
                        },
                        source_component="metadata_store",
                    )
                except Exception:
                    pass
        return json.loads(body) if body else {}


class MetadataStore:
    """Owns MinIO manifests plus Vector, Graph, and SQL detail/metadata projections."""

    def __init__(self, services, file_store: FileStore, embed_text: Callable[[str], Sequence[float]]) -> None:
        self.services = services
        self.file_store = file_store
        qdrant_url = services.qdrant_url
        self.metadata_vectors = QdrantProjection(
            qdrant_url,
            services.qdrant_metadata_collection,
            embed_text,
            services.record_database_interaction,
        )
        self.detail_vectors = QdrantProjection(
            qdrant_url,
            services.qdrant_detail_collection,
            embed_text,
            services.record_database_interaction,
        )
        prefix = str(services.graph_label_prefix or "")
        if prefix and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", prefix):
            raise ValueError("Neo4j label prefix must contain only letters, numbers, and underscores.")
        self.graph_asset_label = f"{prefix}NimbusAsset"
        self.graph_metadata_label = f"{prefix}MetadataUnit"
        self.graph_detail_label = f"{prefix}DetailUnit"
        self.graph_constraint_prefix = f"{prefix.lower()}_" if prefix else ""
        dimensions = {self.metadata_vectors.existing_dimension(), self.detail_vectors.existing_dimension()}
        dimensions.discard(None)
        if len(dimensions) == 1 and hasattr(embed_text, "set_expected_dimension"):
            embed_text.set_expected_dimension(next(iter(dimensions)))
        self.initialize()

    def initialize(self) -> None:
        with self.services.pg() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS nimbus_assets (
                    asset_id TEXT PRIMARY KEY,
                    version_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    chunking_strategy TEXT NOT NULL,
                    databases JSONB NOT NULL DEFAULT '["vector"]'::jsonb,
                    original_key TEXT NOT NULL,
                    manifest_key TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    unit_count INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            connection.execute("ALTER TABLE nimbus_assets ADD COLUMN IF NOT EXISTS unit_count INTEGER NOT NULL DEFAULT 0")
            connection.execute("ALTER TABLE nimbus_assets ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()")
            connection.execute("ALTER TABLE nimbus_assets ADD COLUMN IF NOT EXISTS chunking_strategy TEXT NOT NULL DEFAULT 'recursive'")
            connection.execute("ALTER TABLE nimbus_assets ADD COLUMN IF NOT EXISTS databases JSONB NOT NULL DEFAULT '[\"vector\"]'::jsonb")
            connection.execute("ALTER TABLE nimbus_assets DROP COLUMN IF EXISTS category")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS nimbus_manifests (
                    asset_id TEXT PRIMARY KEY REFERENCES nimbus_assets(asset_id) ON DELETE CASCADE,
                    version_id TEXT NOT NULL,
                    manifest JSONB NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS nimbus_units (
                    unit_id TEXT PRIMARY KEY,
                    asset_id TEXT NOT NULL REFERENCES nimbus_assets(asset_id) ON DELETE CASCADE,
                    version_id TEXT NOT NULL,
                    unit_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    routing JSONB NOT NULL
                )
                """
            )
            connection.execute("ALTER TABLE nimbus_units ADD COLUMN IF NOT EXISTS chunking_strategy TEXT NOT NULL DEFAULT 'recursive'")
            connection.execute("ALTER TABLE nimbus_units ADD COLUMN IF NOT EXISTS storage_targets JSONB NOT NULL DEFAULT '[\"vector\"]'::jsonb")
            connection.execute("ALTER TABLE nimbus_units ADD COLUMN IF NOT EXISTS keywords JSONB NOT NULL DEFAULT '[]'::jsonb")
            connection.execute("ALTER TABLE nimbus_units ADD COLUMN IF NOT EXISTS hierarchy_path JSONB NOT NULL DEFAULT '[]'::jsonb")
            connection.execute("ALTER TABLE nimbus_units ADD COLUMN IF NOT EXISTS location JSONB NOT NULL DEFAULT '{}'::jsonb")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS nimbus_detail_chunks (
                    unit_id TEXT PRIMARY KEY,
                    asset_id TEXT NOT NULL,
                    version_id TEXT NOT NULL,
                    chunking_strategy TEXT NOT NULL,
                    unit_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    attributes JSONB NOT NULL DEFAULT '{}'::jsonb
                )
                """
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_nimbus_detail_asset ON nimbus_detail_chunks(asset_id)")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_nimbus_detail_fulltext ON nimbus_detail_chunks "
                "USING GIN (to_tsvector('english', title || ' ' || content))"
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_nimbus_units_asset ON nimbus_units(asset_id)")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS nimbus_structured_rows (
                    unit_id TEXT NOT NULL,
                    row_number BIGINT NOT NULL,
                    data JSONB NOT NULL,
                    PRIMARY KEY (unit_id, row_number)
                )
                """
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_nimbus_structured_unit ON nimbus_structured_rows(unit_id)")
        self._initialize_graph()

    def _initialize_graph(self) -> None:
        with self.services.neo4j_session() as session:
            for statement in (
                f"CREATE CONSTRAINT {self.graph_constraint_prefix}nimbus_asset_id IF NOT EXISTS "
                f"FOR (n:{self.graph_asset_label}) REQUIRE n.asset_id IS UNIQUE",
                f"CREATE CONSTRAINT {self.graph_constraint_prefix}nimbus_metadata_unit_id IF NOT EXISTS "
                f"FOR (n:{self.graph_metadata_label}) REQUIRE n.unit_id IS UNIQUE",
                f"CREATE CONSTRAINT {self.graph_constraint_prefix}nimbus_detail_unit_id IF NOT EXISTS "
                f"FOR (n:{self.graph_detail_label}) REQUIRE n.unit_id IS UNIQUE",
                f"CREATE FULLTEXT INDEX {self.graph_fulltext_index} IF NOT EXISTS "
                f"FOR (n:{self.graph_detail_label}) ON EACH [n.title, n.content]",
            ):
                session.run(statement)

    @property
    def graph_fulltext_index(self) -> str:
        """Name of the Neo4j full-text index over this namespace's detail chunks."""
        return re.sub(r"[^a-z0-9_]", "_", f"{self.graph_detail_label.lower()}_content")

    def persist(
        self,
        manifest: CanonicalManifest,
        progress=None,
        timeline: Callable[..., object] | None = None,
        settings: dict | None = None,
    ) -> CanonicalManifest:
        def measured(name: str, detail: str, operation, metadata: dict | None = None):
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
                timeline(
                    name, round((time.perf_counter() - started) * 1000, 3), status="success",
                    detail=detail, metadata=metadata or {}, started_at=started_at,
                )
            return value

        writer_concurrency = max(
            1,
            min(int((settings or {}).get("storage_writer_concurrency", 3)), 6),
        )
        report = progress or (lambda _stage, _current, _total, _detail: None)

        def run_parallel(
            branches: list[tuple[str, str, Callable]],
            stage: str,
            *,
            progress_offset: int,
            progress_total: int,
        ) -> dict:
            results: dict[str, Any] = {}
            if not branches:
                return results
            with ThreadPoolExecutor(
                max_workers=min(writer_concurrency, len(branches)),
                thread_name_prefix=f"nimbus-{stage}",
            ) as pool:
                futures = {
                    pool.submit(measured, name, detail, operation): name
                    for name, detail, operation in branches
                }
                for completed, future in enumerate(as_completed(futures), start=1):
                    name = futures[future]
                    results[name] = future.result()
                    report(
                        stage,
                        progress_offset + completed,
                        progress_total,
                        f"Completed {completed} of {len(branches)} parallel {stage.replace('_', ' ')} branches",
                    )
            return results

        selected_targets = {
            target for unit in manifest.units for target in unit.storage_targets
        }
        detail_branches: list[tuple[str, str, Callable]] = []
        if "sql" in selected_targets:
            detail_branches.append((
                "detail_store_sql",
                "Write selected chunk details to PostgreSQL",
                lambda: self._persist_sql_details(manifest.units),
            ))
        if "vector" in selected_targets:
            detail_branches.append((
                "detail_store_vector",
                "Write selected chunk details to Qdrant",
                lambda: self._persist_vector_details(
                    manifest.units,
                    contextual_headers=bool((settings or {}).get("contextual_chunk_headers", False)),
                ),
            ))
        if "graph" in selected_targets:
            detail_branches.append((
                "detail_store_graph",
                "Write selected chunk details to Neo4j",
                lambda: self._persist_graph_details(manifest.units),
            ))
        progress_total = len(detail_branches) + 5
        detail_started_at = time.time()
        detail_started = time.perf_counter()
        report("detail_store", 0, progress_total, "Writing chunks to selected databases in parallel")
        detail_results = run_parallel(
            detail_branches,
            "detail_store",
            progress_offset=0,
            progress_total=progress_total,
        )
        for refs in detail_results.values():
            for unit in manifest.units:
                if unit.unit_id in refs:
                    unit.store_refs.update(refs[unit.unit_id])
        if timeline:
            timeline(
                "detail_store",
                round((time.perf_counter() - detail_started) * 1000, 3),
                status="success",
                detail="All selected detail stores completed before metadata projection",
                metadata={
                    "units": len(manifest.units),
                    "branches": sorted(detail_results),
                    "concurrency": writer_concurrency,
                },
                started_at=detail_started_at,
            )

        manifest_key = f"metadata/{manifest.asset_id}/{manifest.version_id}/manifest.json"
        manifest.source["manifest_key"] = manifest_key
        projection_branches = [
            (
                "graph_projection",
                "Upsert Neo4j metadata and relationships",
                lambda: self._persist_graph(manifest),
            ),
            (
                "vector_projection",
                "Upsert Qdrant metadata vectors",
                lambda: self._persist_metadata_vectors(manifest.units),
            ),
            (
                "sql_projection",
                "Upsert PostgreSQL metadata index",
                lambda: self._persist_registry(manifest, manifest_key=""),
            ),
        ]
        report(
            "metadata_projection",
            len(detail_branches),
            progress_total,
            "Writing all metadata projections in parallel",
        )
        run_parallel(
            projection_branches,
            "metadata_projection",
            progress_offset=len(detail_branches),
            progress_total=progress_total,
        )

        report(
            "manifest",
            len(detail_branches) + 3,
            progress_total,
            "Writing canonical MinIO manifest after all database barriers",
        )
        store_started_at = time.time()
        store_started = time.perf_counter()
        store_error = self._put_manifest_copy(manifest_key, manifest.to_json())
        if timeline:
            timeline(
                "manifest_store", round((time.perf_counter() - store_started) * 1000, 3),
                status="warning" if store_error else "success",
                detail="Store the MinIO copy of the manifest (the PostgreSQL copy is already committed)",
                metadata={"object_key": manifest_key, "units": len(manifest.units),
                          **({"error": store_error} if store_error else {})},
                started_at=store_started_at,
            )
        report("registry", len(detail_branches) + 4, progress_total, "Finalizing PostgreSQL asset registry")
        measured(
            "registry", "Finalize the PostgreSQL manifest pointer",
            lambda: self._update_manifest_key(manifest.asset_id, manifest_key),
            {"asset_id": manifest.asset_id, "units": len(manifest.units)},
        )
        report("persistence", progress_total, progress_total, "Persistence complete")
        return manifest

    def _persist_sql_details(self, units: list[MetadataUnit]) -> dict[str, dict]:
        refs: dict[str, dict] = {}
        with self.services.pg() as connection:
            for unit in units:
                if "sql" not in set(unit.storage_targets):
                    continue
                connection.execute(
                    """
                    INSERT INTO nimbus_detail_chunks(
                        unit_id,asset_id,version_id,chunking_strategy,unit_type,title,content,attributes
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT(unit_id) DO UPDATE SET asset_id=EXCLUDED.asset_id,
                        version_id=EXCLUDED.version_id,chunking_strategy=EXCLUDED.chunking_strategy,
                        unit_type=EXCLUDED.unit_type,title=EXCLUDED.title,content=EXCLUDED.content,
                        attributes=EXCLUDED.attributes
                    """,
                    (unit.unit_id, unit.asset_id, unit.version_id, unit.chunking_strategy, unit.unit_type,
                     unit.title, unit.content, Jsonb(unit.attributes)),
                )
                refs[unit.unit_id] = {
                    "sql": {
                        "database": self.services.namespace,
                        "table": "nimbus_detail_chunks",
                        "unit_id": unit.unit_id,
                    }
                }
        return refs

    def _persist_vector_details(
        self, units: list[MetadataUnit], contextual_headers: bool = False
    ) -> dict[str, dict]:
        """Embed each unit's full text. A contextual header prepends the document and section path."""
        vector_items: list[tuple[str, str, dict]] = []
        refs: dict[str, dict] = {}
        for unit in units:
            if "vector" not in set(unit.storage_targets):
                continue
            point_id = self.detail_vectors.point_id(unit.unit_id)
            # A test bench recipe composes the embedded text; otherwise the contextual header setting decides.
            vector_text = str(unit.attributes.get("embedded_text") or "") or (
                f"{' > '.join(str(part) for part in unit.hierarchy_path if part)}\n\n{unit.content}"
                if contextual_headers and unit.hierarchy_path else unit.content
            )
            payload = {
                "asset_id": unit.asset_id, "unit_id": unit.unit_id, "version_id": unit.version_id,
                "chunking_strategy": unit.chunking_strategy, "unit_type": unit.unit_type, "title": unit.title,
                "content": unit.content,
            }
            vector_items.append((unit.unit_id, vector_text, payload))
            # Each embedded question gets its own vector. Its payload points to its chunk.
            for index, question in enumerate(unit.attributes.get("embedded_questions") or [], 1):
                vector_items.append((f"{unit.unit_id}#question{index}", str(question), payload))
            refs[unit.unit_id] = {
                "vector": {
                    "collection": self.detail_vectors.collection,
                    "point_id": point_id,
                }
            }
        self.detail_vectors.upsert(vector_items)
        return refs

    def _persist_graph_details(self, units: list[MetadataUnit]) -> dict[str, dict]:
        refs: dict[str, dict] = {}
        with self.services.neo4j_session() as session:
            for unit in units:
                if "graph" not in set(unit.storage_targets):
                    continue
                session.run(
                    f"""
                    MERGE (d:{self.graph_detail_label} {{unit_id:$unit_id}})
                    SET d.asset_id=$asset_id, d.chunking_strategy=$chunking_strategy,
                        d.unit_type=$unit_type, d.title=$title, d.content=$content,
                        d.attributes_json=$attributes
                    """,
                    unit_id=unit.unit_id,
                    asset_id=unit.asset_id,
                    chunking_strategy=unit.chunking_strategy,
                    unit_type=unit.unit_type,
                    title=unit.title,
                    content=unit.content,
                    attributes=json.dumps(unit.attributes),
                )
                refs[unit.unit_id] = {
                    "graph": {
                        "database": "neo4j",
                        "label": self.graph_detail_label,
                        "unit_id": unit.unit_id,
                    }
                }
        return refs

    def _persist_graph(self, manifest: CanonicalManifest) -> None:
        with self.services.neo4j_session() as session:
            session.run(
                f"""
                MERGE (a:{self.graph_asset_label} {{asset_id: $asset_id}})
                SET a.version_id=$version_id, a.name=$name, a.chunking_strategy=$chunking_strategy,
                    a.databases=$databases,
                    a.original_key=$original_key, a.checksum=$checksum
                """,
                asset_id=manifest.asset_id, version_id=manifest.version_id, name=manifest.name,
                chunking_strategy=manifest.chunking_strategy, databases=manifest.storage_targets,
                original_key=manifest.source.get("minio_key", ""),
                checksum=manifest.source.get("checksum", ""),
            )
            for unit in manifest.units:
                session.run(
                    f"""
                    MATCH (a:{self.graph_asset_label} {{asset_id:$asset_id}})
                    MERGE (u:{self.graph_metadata_label} {{unit_id:$unit_id}})
                    SET u.asset_id=$asset_id, u.version_id=$version_id,
                        u.chunking_strategy=$chunking_strategy, u.storage_targets=$storage_targets,
                        u.unit_type=$unit_type, u.title=$title, u.summary=$summary,
                        u.keywords=$keywords, u.hierarchy_path=$hierarchy_path,
                        u.parent_unit_id=$parent_unit_id, u.primary_store=$primary_store,
                        u.store_refs_json=$store_refs_json, u.location_json=$location_json
                    MERGE (a)-[:CONTAINS]->(u)
                    """,
                    asset_id=unit.asset_id, unit_id=unit.unit_id, version_id=unit.version_id,
                    chunking_strategy=unit.chunking_strategy, storage_targets=unit.storage_targets,
                    unit_type=unit.unit_type, title=unit.title, summary=unit.summary,
                    keywords=unit.keywords, hierarchy_path=unit.hierarchy_path,
                    parent_unit_id=unit.parent_unit_id or "", primary_store=unit.primary_store,
                    store_refs_json=json.dumps(unit.store_refs), location_json=json.dumps(unit.location),
                )
                if "graph" in unit.store_refs:
                    session.run(
                        f"""
                        MATCH (u:{self.graph_metadata_label} {{unit_id:$unit_id}})
                        MATCH (d:{self.graph_detail_label} {{unit_id:$unit_id}})
                        MERGE (u)-[:HAS_DETAIL]->(d)
                        """,
                        unit_id=unit.unit_id,
                    )
            for unit in manifest.units:
                for relation in unit.relationships:
                    relation_type = relation.type.upper().replace("-", "_")
                    if relation_type not in RELATIONSHIP_TYPES:
                        continue
                    session.run(
                        f"MATCH (s:{self.graph_metadata_label} {{unit_id:$source}}), "
                        f"(t:{self.graph_metadata_label} {{unit_id:$target}}) "
                        f"MERGE (s)-[r:{relation_type}]->(t) SET r.properties_json=$properties",
                        source=unit.unit_id, target=relation.target_unit_id,
                        properties=json.dumps(relation.properties),
                    )

    def _persist_metadata_vectors(self, units: list[MetadataUnit]) -> None:
        items = []
        for unit in units:
            items.append((unit.unit_id, unit.search_text(), {
                "asset_id": unit.asset_id, "unit_id": unit.unit_id, "version_id": unit.version_id,
                "chunking_strategy": unit.chunking_strategy, "unit_type": unit.unit_type, "title": unit.title,
                "summary": unit.summary, "keywords": unit.keywords, "hierarchy_path": unit.hierarchy_path,
                "parent_unit_id": unit.parent_unit_id or "", "primary_store": unit.primary_store,
                "storage_targets": unit.storage_targets,
                "store_refs": unit.store_refs, "location": unit.location,
            }))
        self.metadata_vectors.upsert(items)

    def _persist_registry(self, manifest: CanonicalManifest, manifest_key: str) -> None:
        with self.services.pg() as connection:
            connection.execute(
                """
                INSERT INTO nimbus_assets(
                    asset_id,version_id,name,chunking_strategy,databases,
                    original_key,manifest_key,checksum,unit_count
                )
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT(asset_id) DO UPDATE SET version_id=EXCLUDED.version_id,
                    name=EXCLUDED.name,chunking_strategy=EXCLUDED.chunking_strategy,
                    databases=EXCLUDED.databases,
                    original_key=EXCLUDED.original_key,
                    manifest_key=EXCLUDED.manifest_key,checksum=EXCLUDED.checksum,
                    unit_count=EXCLUDED.unit_count,updated_at=NOW()
                """,
                (manifest.asset_id, manifest.version_id, manifest.name, manifest.chunking_strategy,
                 Jsonb(manifest.storage_targets), manifest.source.get("minio_key", ""),
                 manifest_key, manifest.source.get("checksum", ""),
                 len(manifest.units)),
            )
            connection.execute(
                """
                INSERT INTO nimbus_manifests(asset_id,version_id,manifest)
                VALUES (%s,%s,%s)
                ON CONFLICT(asset_id) DO UPDATE SET version_id=EXCLUDED.version_id,
                    manifest=EXCLUDED.manifest,updated_at=NOW()
                """,
                (manifest.asset_id, manifest.version_id, Jsonb(json.loads(manifest.to_json()))),
            )
            connection.execute("DELETE FROM nimbus_units WHERE asset_id=%s", (manifest.asset_id,))
            with connection.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO nimbus_units(
                        unit_id,asset_id,version_id,unit_type,title,summary,routing,
                        chunking_strategy,storage_targets,keywords,hierarchy_path,location
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    [(unit.unit_id, unit.asset_id, unit.version_id, unit.unit_type, unit.title, unit.summary,
                      Jsonb({"primary_store": unit.primary_store, "store_refs": unit.store_refs,
                             "location": unit.location, "chunking_strategy": unit.chunking_strategy}),
                      unit.chunking_strategy, Jsonb(unit.storage_targets), Jsonb(unit.keywords),
                      Jsonb(unit.hierarchy_path), Jsonb(unit.location)) for unit in manifest.units],
                )

    def _put_manifest_copy(self, manifest_key: str, data: str | bytes) -> str:
        """Write the MinIO copy. Return "" on success, or the error text: PostgreSQL holds the manifest, so a failure is not raised."""
        try:
            self.file_store.put_at(manifest_key, data.encode("utf-8") if isinstance(data, str) else data, "application/json")
        except Exception as exc:  # noqa: BLE001 - the PostgreSQL copy is committed; repair restores MinIO
            return f"{type(exc).__name__}: {exc}"
        return ""

    def _update_manifest_key(self, asset_id: str, manifest_key: str) -> None:
        with self.services.pg() as connection:
            connection.execute(
                "UPDATE nimbus_assets SET manifest_key=%s, updated_at=NOW() WHERE asset_id=%s",
                (manifest_key, asset_id),
            )

    def search_graph_metadata(self, query: str, limit: int = 8) -> list[dict]:
        tokens = search_tokens(query, minimum_length=3)[:12]
        with self.services.neo4j_session() as session:
            rows = session.run(
                f"""
                MATCH (u:{self.graph_metadata_label})
                WHERE size($tokens) = 0 OR any(token IN $tokens WHERE
                    toLower(u.title) CONTAINS token OR toLower(u.summary) CONTAINS token OR token IN u.keywords)
                WITH u, size([token IN $tokens WHERE toLower(u.title) CONTAINS token OR
                    toLower(u.summary) CONTAINS token OR token IN u.keywords]) AS matches
                RETURN u ORDER BY matches DESC, u.title LIMIT $limit
                """,
                tokens=tokens, limit=max(1, min(int(limit), 100)),
            )
            return [self._graph_metadata_payload(record["u"], float(record.get("matches") or 1) / max(1, len(tokens))) for record in rows]

    def search_sql_metadata(self, query: str, limit: int = 8) -> list[dict]:
        """Lexically search the canonical PostgreSQL metadata projection."""
        tokens = search_tokens(query, minimum_length=3)[:12]
        with self.services.pg() as connection:
            if tokens:
                clauses = " OR ".join(
                    "LOWER(title) LIKE %s OR LOWER(summary) LIKE %s OR LOWER(keywords::text) LIKE %s"
                    for _ in tokens
                )
                parameters: list[Any] = []
                for token in tokens:
                    value = f"%{token}%"
                    parameters.extend([value, value, value])
                parameters.append(max(1, min(int(limit), 100)))
                rows = connection.execute(
                    f"SELECT *, ({' + '.join('CASE WHEN LOWER(title) LIKE %s THEN 2 ELSE 0 END' for _ in tokens)}) AS title_hits "
                    f"FROM nimbus_units WHERE {clauses} ORDER BY title_hits DESC, title LIMIT %s",
                    [*[f"%{token}%" for token in tokens], *parameters],
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT *, 1 AS title_hits FROM nimbus_units ORDER BY title LIMIT %s",
                    (max(1, min(int(limit), 100)),),
                ).fetchall()
        results: list[dict] = []
        for row in rows:
            item = dict(row)
            routing = dict(item.pop("routing") or {})
            item.update(routing)
            item["keywords"] = list(item.get("keywords") or [])
            item["hierarchy_path"] = list(item.get("hierarchy_path") or [])
            item["storage_targets"] = list(item.get("storage_targets") or [])
            item["score"] = min(1.0, float(item.pop("title_hits", 0) or 0) / max(1, len(tokens)))
            results.append(item)
        return results

    def search_content_vector(self, query: str, limit: int = 8) -> list[dict]:
        """Rank detail chunks by dense similarity of their full text in Qdrant."""
        return [
            {"unit_id": str(item.get("unit_id") or ""), "score": float(item.get("score") or 0.0),
             "content": str(item.get("content") or "")}
            for item in self.detail_vectors.search(query, max(1, min(int(limit), 100)))
            if item.get("unit_id")
        ]

    def search_content_sql(self, query: str, limit: int = 8) -> list[dict]:
        """Rank detail chunks with PostgreSQL full-text search over their full text."""
        tokens = content_query_tokens(query)
        if not tokens:
            return []
        with self.services.pg() as connection:
            rows = connection.execute(
                """
                SELECT unit_id, content, ts_rank_cd(document, query, 1) AS score
                FROM nimbus_detail_chunks,
                     to_tsvector('english', title || ' ' || content) AS document,
                     to_tsquery('english', %s) AS query
                WHERE document @@ query
                ORDER BY score DESC, unit_id
                LIMIT %s
                """,
                (" | ".join(tokens), max(1, min(int(limit), 100))),
            ).fetchall()
        return [
            {"unit_id": str(row["unit_id"]), "score": float(row["score"] or 0.0), "content": str(row["content"] or "")}
            for row in rows
        ]

    def search_content_graph(self, query: str, limit: int = 8) -> list[dict]:
        """Rank detail chunks with the Neo4j full-text (Lucene BM25) index."""
        tokens = content_query_tokens(query)
        if not tokens:
            return []
        with self.services.neo4j_session() as session:
            rows = session.run(
                "CALL db.index.fulltext.queryNodes($index, $terms) YIELD node, score "
                "RETURN node.unit_id AS unit_id, node.content AS content, score "
                "ORDER BY score DESC LIMIT $limit",
                index=self.graph_fulltext_index,
                terms=" OR ".join(tokens),
                limit=max(1, min(int(limit), 100)),
            )
            return [
                {"unit_id": str(record["unit_id"]), "score": float(record["score"] or 0.0),
                 "content": str(record["content"] or "")}
                for record in rows
                if record["unit_id"]
            ]

    def metadata_for_units(self, unit_ids: Sequence[str]) -> dict[str, dict]:
        """Return the PostgreSQL metadata payload for each known unit ID."""
        wanted = [str(unit_id) for unit_id in dict.fromkeys(unit_ids) if unit_id]
        if not wanted:
            return {}
        with self.services.pg() as connection:
            rows = connection.execute(
                "SELECT * FROM nimbus_units WHERE unit_id = ANY(%s)", (wanted,)
            ).fetchall()
        result: dict[str, dict] = {}
        for row in rows:
            item = dict(row)
            item.update(dict(item.pop("routing") or {}))
            item["keywords"] = list(item.get("keywords") or [])
            item["hierarchy_path"] = list(item.get("hierarchy_path") or [])
            item["storage_targets"] = list(item.get("storage_targets") or [])
            result[str(item["unit_id"])] = item
        return result

    def related_units(self, unit_ids: Sequence[str], relation: str) -> dict[str, list[dict]]:
        """Return linked metadata units for each seed: "neighbors" (NEXT both ways) or "parent" (PART_OF)."""
        seeds = [str(unit_id) for unit_id in dict.fromkeys(unit_ids) if unit_id]
        if not seeds or relation not in {"neighbors", "parent"}:
            return {}
        pattern = (
            "(seed)-[r:NEXT]-(u)" if relation == "neighbors" else "(seed)-[r:PART_OF]->(u)"
        )
        with self.services.neo4j_session() as session:
            rows = session.run(
                f"MATCH (seed:{self.graph_metadata_label}) WHERE seed.unit_id IN $seeds "
                f"MATCH {pattern} WHERE u:{self.graph_metadata_label} "
                "RETURN seed.unit_id AS seed, u, startNode(r) = u AS before",
                seeds=seeds,
            )
            linked: dict[str, list[dict]] = {}
            for record in rows:
                payload = self._graph_metadata_payload(record["u"], 0.0)
                payload["before"] = bool(record["before"])
                linked.setdefault(str(record["seed"]), []).append(payload)
            return linked

    def graph_expand(self, unit_ids: list[str], limit: int = 12) -> list[dict]:
        if not unit_ids:
            return []
        with self.services.neo4j_session() as session:
            rows = session.run(
                f"""
                MATCH (seed:{self.graph_metadata_label})-[r]-(u:{self.graph_metadata_label})
                WHERE seed.unit_id IN $unit_ids
                RETURN DISTINCT u, type(r) AS relation LIMIT $limit
                """,
                unit_ids=unit_ids, limit=max(1, min(int(limit), 100)),
            )
            return [dict(self._graph_metadata_payload(record["u"], 0.45), relation=record["relation"]) for record in rows]

    def fetch_detail(
        self,
        metadata: dict,
        max_rows: int = 100,
        databases: tuple[str, ...] | list[str] | None = None,
    ) -> str:
        refs = metadata.get("store_refs") or {}
        primary = metadata.get("primary_store")
        if databases is not None:
            selected = tuple(databases)
            if primary in selected:
                content = self._fetch_detail_from_store(
                    str(primary), metadata, refs, max_rows
                )
                if content:
                    return content
            for database in selected:
                if database == primary:
                    continue
                content = self._fetch_detail_from_store(
                    database, metadata, refs, max_rows
                )
                if content:
                    return content
            return ""
        if primary == "sql" and refs.get("sql"):
            return self.fetch_sql(str(metadata.get("unit_id")), max_rows)
        if primary == "graph" and refs.get("graph"):
            return self.fetch_graph(str(metadata.get("unit_id")))
        vector_ref = refs.get("vector") or {}
        if vector_ref.get("point_id"):
            payload = self.detail_vectors.get(str(vector_ref["point_id"]))
            if payload and payload.get("content"):
                return str(payload["content"])
        if refs.get("graph"):
            return self.fetch_graph(str(metadata.get("unit_id")))
        return ""

    def _fetch_detail_from_store(
        self,
        database: str,
        metadata: dict,
        refs: dict,
        max_rows: int,
    ) -> str:
        if database == "sql" and refs.get("sql"):
            return self.fetch_sql(str(metadata.get("unit_id")), max_rows)
        if database == "graph" and refs.get("graph"):
            return self.fetch_graph(str(metadata.get("unit_id")))
        if database == "vector":
            vector_ref = refs.get("vector") or {}
            if vector_ref.get("point_id"):
                payload = self.detail_vectors.get(str(vector_ref["point_id"]))
                if payload and payload.get("content"):
                    return str(payload["content"])
        return ""

    def fetch_sql(self, unit_id: str, max_rows: int = 100) -> str:
        with self.services.pg() as connection:
            row = connection.execute(
                "SELECT content FROM nimbus_detail_chunks WHERE unit_id=%s", (unit_id,)
            ).fetchone()
        return str(row["content"] or "") if row else ""

    def search_sql_rows(self, unit_id: str, query: str, max_rows: int = 250) -> str:
        content = self.fetch_sql(unit_id, max_rows)
        if not content:
            return ""
        tokens = [token for token in search_tokens(query, 3) if token not in {
            "what", "which", "where", "when", "show", "find", "about", "from", "with", "that", "this",
        }][:8]
        if not tokens:
            return content
        paragraphs = [part for part in re.split(r"\n\s*\n", content) if part.strip()]
        matches = [part for part in paragraphs if any(token in part.lower() for token in tokens)]
        return "\n\n".join(matches) if matches else content

    def fetch_graph(self, unit_id: str) -> str:
        with self.services.neo4j_session() as session:
            row = session.run(
                f"MATCH (d:{self.graph_detail_label} {{unit_id:$unit_id}}) "
                "RETURN d.content AS content",
                unit_id=unit_id,
            ).single()
        return str(row["content"] or "") if row else ""

    def detail_chunks(self) -> list[dict]:
        """Every stored detail chunk, read from PostgreSQL, Neo4j, and Qdrant. A store that does not answer is skipped.

        The BM25 branch rebuilds its corpus from this after a restart, whichever detail stores a recipe selects.
        """
        found: dict[str, dict] = {}
        for read in (self._sql_detail_chunks, self._graph_detail_chunks, self.detail_vectors.payloads):
            try:
                rows = read()
            except Exception:  # noqa: BLE001 - the other stores still give a corpus
                continue
            for row in rows:
                unit_id = str(row.get("unit_id") or "")
                if unit_id and row.get("content") and unit_id not in found:
                    found[unit_id] = {"unit_id": unit_id, "asset_id": str(row.get("asset_id") or ""),
                                      "title": str(row.get("title") or ""), "content": str(row["content"])}
        return list(found.values())

    def _sql_detail_chunks(self) -> list[dict]:
        with self.services.pg() as connection:
            return [dict(row) for row in connection.execute(
                "SELECT unit_id, asset_id, title, content FROM nimbus_detail_chunks").fetchall()]

    def _graph_detail_chunks(self) -> list[dict]:
        with self.services.neo4j_session() as session:
            return [dict(record) for record in session.run(
                f"MATCH (d:{self.graph_detail_label}) "
                "RETURN d.unit_id AS unit_id, d.asset_id AS asset_id, d.title AS title, d.content AS content")]

    def asset(self, asset_id: str) -> dict | None:
        with self.services.pg() as connection:
            row = connection.execute("SELECT * FROM nimbus_assets WHERE asset_id=%s", (asset_id,)).fetchone()
        return dict(row) if row else None

    def assets(self) -> list[dict]:
        with self.services.pg() as connection:
            rows = connection.execute(
                "SELECT * FROM nimbus_assets ORDER BY updated_at DESC, created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def manifest(self, asset_id: str) -> dict | None:
        """The manifest from MinIO; when MinIO lacks it, the PostgreSQL copy, written back to MinIO."""
        asset = self.asset(asset_id)
        if not asset:
            return None
        key = str(asset["manifest_key"])
        try:
            data, _content_type = self.file_store.get(key)
        except ObjectNotFound:
            stored = self._manifest_copy(asset_id)
            if stored is None:
                raise
            self._put_manifest_copy(key, json.dumps(stored, ensure_ascii=False, indent=2))
            return stored
        return json.loads(data.decode("utf-8"))

    def _manifest_copy(self, asset_id: str) -> dict | None:
        with self.services.pg() as connection:
            row = connection.execute("SELECT manifest FROM nimbus_manifests WHERE asset_id=%s", (asset_id,)).fetchone()
        if not row:
            return None
        value = row["manifest"]
        return json.loads(value) if isinstance(value, (str, bytes)) else value

    def restore_manifest(self, asset_id: str) -> bool:
        """Write the PostgreSQL copy of the manifest back to MinIO. False when there is no copy to restore."""
        asset = self.asset(asset_id)
        stored = self._manifest_copy(asset_id) if asset else None
        if asset is None or stored is None:
            return False
        self.file_store.put_at(
            str(asset["manifest_key"]), json.dumps(stored, ensure_ascii=False, indent=2).encode("utf-8"), "application/json")
        return True

    def backfill_manifest_copies(self) -> int:
        """Copy the MinIO manifest of each asset that has no PostgreSQL copy. Skips a manifest missing from MinIO."""
        with self.services.pg() as connection:
            have = {str(row["asset_id"]) for row in connection.execute("SELECT asset_id FROM nimbus_manifests").fetchall()}
        copied = 0
        for asset in self.assets():
            asset_id = str(asset["asset_id"])
            if asset_id in have or not asset.get("manifest_key"):
                continue
            try:
                data, _content_type = self.file_store.get(str(asset["manifest_key"]))
                stored = json.loads(data.decode("utf-8"))
            except ObjectNotFound:
                continue
            with self.services.pg() as connection:
                connection.execute(
                    """
                    INSERT INTO nimbus_manifests(asset_id,version_id,manifest)
                    VALUES (%s,%s,%s)
                    ON CONFLICT(asset_id) DO NOTHING
                    """,
                    (asset_id, str(asset["version_id"]), Jsonb(stored)),
                )
            copied += 1
        return copied

    def original_for_asset(self, asset_id: str) -> tuple[bytes, str] | None:
        with self.services.pg() as connection:
            row = connection.execute("SELECT original_key FROM nimbus_assets WHERE asset_id=%s", (asset_id,)).fetchone()
        return self.file_store.get(str(row["original_key"])) if row else None

    def delete_asset(self, asset_id: str, unit_ids: Sequence[str] | None = None) -> None:
        self.metadata_vectors.delete_asset(asset_id)
        self.detail_vectors.delete_asset(asset_id)
        with self.services.neo4j_session() as session:
            session.run(
                f"MATCH (a:{self.graph_asset_label} {{asset_id:$asset_id}}) "
                "OPTIONAL MATCH (a)-[:CONTAINS]->(u) "
                "OPTIONAL MATCH (u)-[:HAS_DETAIL]->(d) DETACH DELETE a,u,d",
                asset_id=asset_id,
            )
        with self.services.pg() as connection:
            if unit_ids:
                connection.execute(
                    "DELETE FROM nimbus_structured_rows WHERE unit_id = ANY(%s)",
                    ([str(unit_id) for unit_id in unit_ids],),
                )
                connection.execute(
                    "DELETE FROM nimbus_detail_chunks WHERE unit_id = ANY(%s)",
                    ([str(unit_id) for unit_id in unit_ids],),
                )
            connection.execute("DELETE FROM nimbus_detail_chunks WHERE asset_id=%s", (asset_id,))
            connection.execute("DELETE FROM nimbus_structured_rows WHERE unit_id IN (SELECT unit_id FROM nimbus_units WHERE asset_id=%s)", (asset_id,))
            connection.execute("DELETE FROM nimbus_assets WHERE asset_id=%s", (asset_id,))

    def prune_asset(self, asset_id: str, keep_unit_ids: Sequence[str], databases: Sequence[str]) -> None:
        """Remove records left by an earlier ingestion of the same asset.

        Unit IDs depend on the position of a chunk, not on the chunking strategy, so a
        re-ingestion that makes fewer chunks, or selects other detail stores, would otherwise
        leave old chunks searchable. Run this only after the new version is committed.
        """
        keep = [str(unit_id) for unit_id in keep_unit_ids]
        selected = set(databases)
        self.metadata_vectors.delete_asset_units_except(asset_id, keep)
        self.detail_vectors.delete_asset_units_except(asset_id, keep if "vector" in selected else [])
        keep_graph_details = keep if "graph" in selected else []
        with self.services.neo4j_session() as session:
            session.run(
                f"MATCH (u:{self.graph_metadata_label} {{asset_id:$asset_id}}) "
                "WHERE NOT u.unit_id IN $keep DETACH DELETE u",
                asset_id=asset_id, keep=keep,
            ).consume()
            session.run(
                f"MATCH (d:{self.graph_detail_label} {{asset_id:$asset_id}}) "
                "WHERE NOT d.unit_id IN $keep DETACH DELETE d",
                asset_id=asset_id, keep=keep_graph_details,
            ).consume()
        keep_sql_details = keep if "sql" in selected else []
        with self.services.pg() as connection:
            stale_rows = [
                row["unit_id"] for row in connection.execute(
                    "SELECT unit_id FROM nimbus_detail_chunks WHERE asset_id=%s AND NOT (unit_id = ANY(%s))",
                    (asset_id, keep_sql_details),
                ).fetchall()
            ]
            if stale_rows:
                connection.execute("DELETE FROM nimbus_structured_rows WHERE unit_id = ANY(%s)", (stale_rows,))
                connection.execute("DELETE FROM nimbus_detail_chunks WHERE unit_id = ANY(%s)", (stale_rows,))
            connection.execute(
                "DELETE FROM nimbus_units WHERE asset_id=%s AND NOT (unit_id = ANY(%s))", (asset_id, keep),
            )

    def clear_all(self) -> dict:
        """Clear only this store's namespaced evaluation or primary data."""
        self.metadata_vectors.clear()
        self.detail_vectors.clear()
        with self.services.neo4j_session() as session:
            row = session.run(
                f"MATCH (n) WHERE n:{self.graph_asset_label} "
                f"OR n:{self.graph_metadata_label} OR n:{self.graph_detail_label} "
                "RETURN count(n) AS removed"
            ).single()
            graph_nodes = int(row["removed"] or 0) if row else 0
            session.run(
                f"MATCH (n) WHERE n:{self.graph_asset_label} "
                f"OR n:{self.graph_metadata_label} OR n:{self.graph_detail_label} "
                "DETACH DELETE n"
            ).consume()
        with self.services.pg() as connection:
            connection.execute(
                "TRUNCATE nimbus_structured_rows, nimbus_detail_chunks, "
                "nimbus_units, nimbus_assets CASCADE"
            )
        objects = self.file_store.clear()
        return {
            "assets": 0,
            "objects_removed": objects,
            "graph_nodes_removed": graph_nodes,
            "vector_collections_cleared": [
                self.metadata_vectors.collection,
                self.detail_vectors.collection,
            ],
        }

    @staticmethod
    def _graph_metadata_payload(node, score: float) -> dict:
        data = dict(node)
        for key in ("store_refs", "location"):
            raw = data.pop(f"{key}_json", "{}")
            try:
                data[key] = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                data[key] = {}
        data["score"] = score
        return data
