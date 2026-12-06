"""Fuse ranked branch lists into one candidate list."""

from __future__ import annotations

from typing import Mapping, Sequence

from chunking.text import search_tokens

LEGACY_STOPWORDS = {"the", "and", "for", "what", "which", "show", "find", "with", "from", "does", "this"}


def _ranked(branch: dict) -> list[dict]:
    """Return the branch results in rank order, one entry for each unit ID."""
    seen: set[str] = set()
    ranked: list[dict] = []
    for item in sorted(branch.get("results") or [], key=lambda value: -float(value.get("score") or 0.0)):
        unit_id = str(item.get("unit_id") or "")
        if unit_id and unit_id not in seen:
            seen.add(unit_id)
            ranked.append(item)
    return ranked


def _merge(target: dict, item: dict, branch: str) -> None:
    for key, value in item.items():
        if key == "score":
            continue
        if key == "content":
            if value and not target.get("content"):
                target["content"] = value
        elif key not in target or target[key] in (None, "", [], {}):
            target[key] = value
    target.setdefault("branches", [])
    if branch not in target["branches"]:
        target["branches"].append(branch)


def branch_weight(name: str, weights: Mapping[str, float] | None) -> float:
    """The weight of a branch by its database: metadata_vector_2 -> vector, bm25 -> bm25. Default 1."""
    if not weights:
        return 1.0
    parts = name.split("_")
    key = parts[1] if len(parts) > 1 and parts[0] in {"metadata", "content"} else parts[0]
    return float(weights.get(key, 1.0))


def reciprocal_rank_fusion(branches: Sequence[dict], k: int = 60, weights: Mapping[str, float] | None = None) -> list[dict]:
    """Score each unit by the sum of weight / (k + rank) over the branches that return it."""
    fused: dict[str, dict] = {}
    for branch in branches:
        weight = branch_weight(str(branch.get("name") or ""), weights)
        for rank, item in enumerate(_ranked(branch), start=1):
            unit_id = str(item["unit_id"])
            target = fused.setdefault(unit_id, {"unit_id": unit_id, "score": 0.0})
            target["score"] += weight / (max(1, int(k)) + rank)
            _merge(target, item, str(branch.get("name") or "branch"))
    return sorted(fused.values(), key=lambda item: (-item["score"], item["unit_id"]))


def weighted_fusion(branches: Sequence[dict], weights: Mapping[str, float] | None = None) -> list[dict]:
    """Normalize each branch to 0..1 with min-max scaling, multiply by the branch weight, then add the scores."""
    fused: dict[str, dict] = {}
    for branch in branches:
        weight = branch_weight(str(branch.get("name") or ""), weights)
        ranked = _ranked(branch)
        if not ranked:
            continue
        scores = [float(item.get("score") or 0.0) for item in ranked]
        low, high = min(scores), max(scores)
        for item, score in zip(ranked, scores):
            unit_id = str(item["unit_id"])
            normalized = 1.0 if high == low else (score - low) / (high - low)
            target = fused.setdefault(unit_id, {"unit_id": unit_id, "score": 0.0})
            target["score"] += weight * normalized
            _merge(target, item, str(branch.get("name") or "branch"))
    return sorted(fused.values(), key=lambda item: (-item["score"], item["unit_id"]))


def legacy_fusion(branches: Sequence[dict], query: str) -> list[dict]:
    """The original Nimbus formula: best raw score, then a word-overlap and title boost."""
    best: dict[str, dict] = {}
    for branch in branches:
        for item in branch.get("results") or []:
            unit_id = str(item.get("unit_id") or "")
            if not unit_id:
                continue
            current = best.get(unit_id)
            if current is None:
                best[unit_id] = {**item, "branches": [str(branch.get("name") or "branch")]}
                continue
            _merge(current, item, str(branch.get("name") or "branch"))
            if float(item.get("score") or 0) > float(current.get("score") or 0):
                current["score"] = item.get("score")
    tokens = {token for token in search_tokens(query) if token not in LEGACY_STOPWORDS}
    for item in best.values():
        searchable = " ".join([
            str(item.get("title") or ""), str(item.get("summary") or ""),
            " ".join(item.get("keywords") or []), " ".join(item.get("hierarchy_path") or []),
        ]).lower()
        lexical = sum(1 for token in tokens if token in searchable) / max(1, len(tokens))
        title = str(item.get("title") or "").lower()
        title_boost = 0.18 * (sum(1 for token in tokens if token in title) / max(1, len(tokens)))
        item["score"] = (0.55 * float(item.get("score") or 0)) + (0.65 * lexical) + title_boost
    return sorted(best.values(), key=lambda item: (-float(item["score"]), str(item["unit_id"])))


def fuse(
    branches: Sequence[dict], method: str, query: str, rrf_k: int = 60, weights: Mapping[str, float] | None = None
) -> list[dict]:
    if method == "rrf":
        return reciprocal_rank_fusion(branches, rrf_k, weights)
    if method == "weighted":
        return weighted_fusion(branches, weights)
    if method == "legacy":
        return legacy_fusion(branches, query)
    raise ValueError(f"Unknown fusion method {method!r}.")
