"""Rerankers: MMR diversity and a cross-encoder rerank API."""

from __future__ import annotations

import math
import os
from typing import Sequence

import httpx

from chunking.text import search_tokens


def _candidate_text(item: dict) -> str:
    return str(item.get("content") or "") or " ".join(
        [str(item.get("title") or ""), str(item.get("summary") or "")]
    )


def mmr_rerank(candidates: Sequence[dict], top_k: int, diversity_lambda: float = 0.7) -> list[dict]:
    """Maximal marginal relevance: trade fused relevance against overlap with units already chosen.

    Relevance is the fused score scaled to 0..1. Similarity is the Jaccard overlap of word sets.
    A lambda of 1.0 keeps the fused order; lower values prefer diverse units.
    """
    pool = [dict(item) for item in candidates]
    if len(pool) < 2:
        return pool
    scores = [float(item.get("score") or 0.0) for item in pool]
    low, high = min(scores), max(scores)
    relevance = [1.0 if high == low else (score - low) / (high - low) for score in scores]
    words = [set(search_tokens(_candidate_text(item), 3)) for item in pool]
    chosen: list[int] = []
    remaining = list(range(len(pool)))
    while remaining and len(chosen) < max(1, int(top_k)):
        def value(index: int) -> float:
            overlap = max(
                (len(words[index] & words[other]) / max(1, len(words[index] | words[other])) for other in chosen),
                default=0.0,
            )
            return diversity_lambda * relevance[index] - (1.0 - diversity_lambda) * overlap
        best = max(remaining, key=lambda index: (value(index), -index))
        chosen.append(best)
        remaining.remove(best)
    ordered = [pool[index] for index in chosen] + [pool[index] for index in remaining]
    for rank, item in enumerate(ordered):
        item["rerank_score"] = round(1.0 - rank / max(1, len(ordered)), 6)
    return ordered


class ApiReranker:
    """Calls a Cohere-style POST /rerank endpoint, served by llama.cpp, Infinity, Jina, and others."""

    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None,
                 timeout: float = 30.0, transport: httpx.BaseTransport | None = None) -> None:
        self.base_url = (base_url if base_url is not None else os.environ.get("RERANK_BASE_URL") or "").rstrip("/")
        self.model = model if model is not None else os.environ.get("RERANK_MODEL") or ""
        self.api_key = api_key if api_key is not None else os.environ.get("RERANK_API_KEY") or ""
        self.timeout = timeout
        self.transport = transport

    @property
    def configured(self) -> bool:
        return bool(self.base_url)

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        if not self.configured:
            raise RuntimeError("The rerank API is not configured. Set RERANK_BASE_URL in .env.")
        if len(candidates) < 2:
            return list(candidates)
        documents = [_candidate_text(item)[:4000] for item in candidates]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            response = client.post(
                f"{self.base_url}/rerank",
                json={"model": self.model, "query": query[:4000], "documents": documents, "top_n": len(documents)},
                headers=headers,
            )
        if response.is_error:
            raise RuntimeError(f"Rerank API returned HTTP {response.status_code}: {response.text[:300]}")
        body = response.json()
        rows = body.get("results") if isinstance(body, dict) else body
        if not isinstance(rows, list):
            raise ValueError("Rerank API response has no results list.")
        scored: dict[int, float] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            index = int(row.get("index", -1))
            score = row.get("relevance_score", row.get("score"))
            if 0 <= index < len(candidates) and isinstance(score, (int, float)) and math.isfinite(score):
                scored[index] = float(score)
        if not scored:
            raise ValueError("Rerank API returned no usable scores.")
        order = sorted(scored, key=lambda index: -scored[index])
        order += [index for index in range(len(candidates)) if index not in scored]
        result = []
        for index in order:
            item = dict(candidates[index])
            if index in scored:
                item["rerank_score"] = scored[index]
            result.append(item)
        return result
