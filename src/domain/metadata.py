"""Canonical metadata contract shared by every Nimbus chunking strategy.

Database identifiers never escape their adapter.  ``asset_id``, ``unit_id``
and ``version_id`` are the only cross-store identities.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


SCHEMA_VERSION = "1.0"
EXTRACTION_VERSION = "nimbus-chunking-v2"


class ChunkingStrategy(str, Enum):
    FIXED_SIZE = "fixed_size"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"
    STRUCTURE_AWARE = "structure_aware"
    SLIDING_WINDOW = "sliding_window"
    PARENT_CHILD = "parent_child"
    AGENTIC = "agentic"
    QUERY_AWARE = "query_aware"
    NO_CHUNKING = "no_chunking"

    @classmethod
    def parse(cls, value: object) -> "ChunkingStrategy":
        normalized = re.sub(r"[\s-]+", "_", str(value or "").strip().lower())
        aliases = {
            "fixed": "fixed_size", "sentences": "sentence", "paragraphs": "paragraph",
            "sliding": "sliding_window", "parentchild": "parent_child", "none": "no_chunking",
            "no_chunk": "no_chunking", "structure": "structure_aware", "query": "query_aware",
        }
        normalized = aliases.get(normalized, normalized)
        try:
            return cls(normalized)
        except ValueError as exc:
            choices = ", ".join(item.value for item in cls)
            raise ValueError(f"A chunking strategy is required. Choose one of: {choices}.") from exc


class StorageTarget(str, Enum):
    VECTOR = "vector"
    GRAPH = "graph"
    SQL = "sql"

    @classmethod
    def parse_many(cls, values: Any) -> tuple[str, ...]:
        if isinstance(values, str):
            values = [item for item in re.split(r"[,\s]+", values) if item]
        if not isinstance(values, (list, tuple, set)):
            raise ValueError("Select at least one database: vector, graph, or sql.")
        normalized: list[str] = []
        for value in values:
            try:
                target = cls(str(value).strip().lower()).value
            except ValueError as exc:
                raise ValueError(f"Unknown database {value!r}. Choose vector, graph, or sql.") from exc
            if target not in normalized:
                normalized.append(target)
        if not normalized:
            raise ValueError("Select at least one database: vector, graph, or sql.")
        return tuple(normalized)


@dataclass(slots=True)
class Relationship:
    type: str
    target_unit_id: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MetadataUnit:
    asset_id: str
    unit_id: str
    version_id: str
    chunking_strategy: str
    unit_type: str
    title: str
    summary: str
    content: str
    keywords: list[str] = field(default_factory=list)
    hierarchy_path: list[str] = field(default_factory=list)
    parent_unit_id: str | None = None
    location: dict[str, Any] = field(default_factory=dict)
    primary_store: str = "vector"
    storage_targets: list[str] = field(default_factory=lambda: ["vector"])
    store_refs: dict[str, Any] = field(default_factory=dict)
    relationships: list[Relationship] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)

    def search_text(self) -> str:
        values = [self.unit_type, self.title, self.summary]
        values.extend(self.keywords)
        values.extend(self.hierarchy_path)
        return "\n".join(str(value).strip() for value in values if str(value).strip())

    def manifest_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("content", None)
        attributes = dict(payload.get("attributes") or {})
        attributes.pop("rows", None)
        payload["attributes"] = attributes
        return payload


@dataclass(slots=True)
class CanonicalManifest:
    asset_id: str
    version_id: str
    chunking_strategy: str
    name: str
    source: dict[str, Any]
    security: dict[str, Any]
    extraction: dict[str, Any]
    units: list[MetadataUnit]
    schema_version: str = SCHEMA_VERSION

    @property
    def storage_targets(self) -> list[str]:
        return sorted({target for unit in self.units for target in unit.storage_targets})

    def to_dict(self, include_content: bool = False) -> dict[str, Any]:
        units = []
        for unit in self.units:
            payload = asdict(unit) if include_content else unit.manifest_dict()
            units.append(payload)
        return {
            "schema_version": self.schema_version,
            "asset_id": self.asset_id,
            "version_id": self.version_id,
            "chunking_strategy": self.chunking_strategy,
            "databases": self.storage_targets,
            "name": self.name,
            "source": self.source,
            "security": self.security,
            "extraction": self.extraction,
            "units": units,
        }

    def to_json(self, include_content: bool = False) -> bytes:
        return json.dumps(self.to_dict(include_content), ensure_ascii=False, indent=2).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_asset_id(name: str, checksum: str) -> str:
    value = uuid.uuid5(uuid.NAMESPACE_URL, f"nimbus:asset:{name}:{checksum}")
    return f"asset_{value.hex}"


def stable_version_id(asset_id: str, extractor_version: str = EXTRACTION_VERSION) -> str:
    value = uuid.uuid5(uuid.NAMESPACE_URL, f"nimbus:version:{asset_id}:{extractor_version}")
    return f"version_{value.hex}"


def stable_unit_id(asset_id: str, logical_path: str, unit_type: str, ordinal: int) -> str:
    value = uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"nimbus:unit:{asset_id}:{logical_path}:{unit_type}:{int(ordinal)}",
    )
    return f"unit_{value.hex}"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
