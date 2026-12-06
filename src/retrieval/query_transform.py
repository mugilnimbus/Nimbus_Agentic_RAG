"""The query set that a query transform produces: rewrite, multi-query, and HyDE fail open to the original query."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class QuerySet:
    """The queries each branch kind runs: lexical branches and dense branches can differ."""

    original: str
    lexical: tuple[str, ...]
    dense: tuple[str, ...]
    transform: str = "none"
    status: str = "success"
    error: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def untransformed(query: str, transform: str = "none", error: str = "") -> QuerySet:
    return QuerySet(query, (query,), (query,), transform, "fallback" if error else "success", error)
