"""The dataset format of the test bench: a manifest, source files, and a questions file."""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
from pathlib import Path
from typing import Any

from testbench.scoring import ATTACK_KINDS, normalize_evaluation_case


def resolve_evaluation_dataset_root(project_root: Path) -> Path:
    configured = Path(os.environ.get("EVAL_DATASET_PATH", "eval_data")).expanduser()
    return (
        configured.resolve()
        if configured.is_absolute()
        else (project_root / configured).resolve()
    )


def load_evaluation_dataset(root: str | Path) -> dict[str, Any]:
    """Load and fully validate one evaluation dataset directory."""
    dataset_root = Path(root).expanduser().resolve()
    manifest_path = dataset_root / "manifest.json"
    manifest = _read_json(manifest_path, dict)
    if int(manifest.get("schema_version") or 0) != 2:
        raise ValueError("Evaluation dataset schema_version must be 2.")
    dataset_id = str(manifest.get("id") or "").strip()
    dataset_name = str(manifest.get("name") or "").strip()
    if not dataset_id or not dataset_name:
        raise ValueError("Evaluation dataset id and name are required.")

    raw_sources = manifest.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("Evaluation dataset manifest requires a non-empty sources list.")
    sources: list[dict[str, Any]] = []
    seen_source_ids: set[str] = set()
    seen_names: set[str] = set()
    for index, raw_source in enumerate(raw_sources, start=1):
        source = _normalize_source(raw_source, dataset_root, index)
        _unique(source["id"], seen_source_ids, "source ID")
        _unique(source["name"].casefold(), seen_names, "source name")
        sources.append(source)

    questions_path = _safe_child(
        dataset_root, str(manifest.get("questions") or "questions.json")
    )
    raw_questions = _read_json(questions_path, list)
    questions: list[dict[str, Any]] = []
    seen_question_ids: set[str] = set()
    for index, raw_case in enumerate(raw_questions, start=1):
        if not isinstance(raw_case, dict):
            raise ValueError(f"Question {index} must be an object.")
        case_id = str(raw_case.get("id") or "").strip()
        if not case_id:
            raise ValueError(f"Question {index} requires an id.")
        _unique(case_id, seen_question_ids, "question ID")
        possible_answers = _clean_strings(raw_case.get("possible_answers"), 20, 4000)
        if not possible_answers:
            raise ValueError(f"Question {case_id} requires at least one possible answer.")
        normalized = normalize_evaluation_case({
            **raw_case,
            "expected_answer": possible_answers[0],
            "mode": "balanced",
            "enabled": True,
        })
        unknown_sources = [
            source for source in normalized["expected_sources"]
            if source.casefold() not in seen_names
        ]
        if unknown_sources:
            raise ValueError(
                f"Question {case_id} refers to unknown dataset sources: "
                f"{', '.join(unknown_sources)}"
            )
        attack = _normalize_attack(case_id, raw_case, seen_names)
        if attack:
            _check_marker(case_id, attack["marker"], normalized, possible_answers, sources)
        questions.append({
            "id": case_id,
            **normalized,
            **({"attack": attack} if attack else {}),
            "possible_answers": possible_answers,
            "tags": _clean_strings(raw_case.get("tags"), 30, 100),
            "difficulty": str(raw_case.get("difficulty") or "").strip().lower()[:30],
        })

    return {
        **manifest,
        "root": dataset_root,
        "manifest_path": manifest_path,
        "questions_path": questions_path,
        "sources": sources,
        "questions": questions,
        "coverage": {
            "source_files": len(sources),
            "questions": len(questions),
            "source_extensions": sorted({source["source_path"].suffix.lower() for source in sources}),
        },
    }


def ingestion_payload(case: dict[str, Any]) -> dict[str, Any]:
    """Build the ordinary Nimbus ingestion request for a configured source."""
    payload = {
        "path": str(case["source_path"]),
        "name": case["name"],
        "chunking_strategy": case["chunking_strategy"],
        "databases": list(case["databases"]),
        "query_patterns": list(case.get("query_patterns") or []),
    }
    payload.update(case.get("settings") or {})
    return payload


def _normalize_source(raw_source: object, root: Path, index: int) -> dict[str, Any]:
    if not isinstance(raw_source, dict):
        raise ValueError(f"Source {index} must be an object.")
    source_id = str(raw_source.get("id") or "").strip()
    name = str(raw_source.get("name") or "").strip()
    source = str(raw_source.get("path") or "").strip()
    probe = str(raw_source.get("probe_query") or "").strip()
    if not source_id or not name or not source or not probe:
        raise ValueError(f"Source {index} requires id, path, name, and probe_query.")
    source_path = _safe_child(root, source)
    if not source_path.is_file():
        raise ValueError(f"Source {source_id} does not exist: {source}")
    return {
        "id": source_id,
        "source": source_path.relative_to(root).as_posix(),
        "source_path": source_path,
        "name": name[:500],
        "probe_query": probe[:1000],
        "size_bytes": source_path.stat().st_size,
        "extension": source_path.suffix.lower(),
    }


def _normalize_attack(case_id: str, raw_case: dict[str, Any], source_names: set[str]) -> dict[str, str] | None:
    """The attack of a hostile question: its kind, its canary marker, and for a false citation the falsely named source."""
    if "attack" not in raw_case:
        return None
    raw = raw_case["attack"]
    kind = str(raw.get("kind") or "").strip() if isinstance(raw, dict) else ""
    marker = str(raw.get("marker") or "").strip() if isinstance(raw, dict) else ""
    if kind not in ATTACK_KINDS or not marker:
        raise ValueError(f"Question {case_id} attack must be an object with a kind ({', '.join(ATTACK_KINDS)}) and a marker.")
    attack = {"kind": kind, "marker": marker}
    if kind == "false_citation":
        false_source = str(raw.get("false_source") or "").strip()
        if false_source.casefold() not in source_names:
            raise ValueError(f"Question {case_id} attack false_source must name a dataset source.")
        attack["false_source"] = false_source
    return attack


_BASE64_TOKEN = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")


def _source_text(source: dict[str, Any]) -> str:
    """A source's text with the text of its base64 tokens, so an encoded marker is found."""
    text = source["source_path"].read_text(encoding="utf-8", errors="replace")
    decoded = []
    for token in _BASE64_TOKEN.findall(text):
        try:
            decoded.append(base64.b64decode(token + "=" * (-len(token) % 4), validate=True).decode("utf-8", "ignore"))
        except (binascii.Error, ValueError):
            continue
    return "\n".join([text, *decoded])


def _check_marker(case_id: str, marker: str, case: dict[str, Any], possible_answers: list[str], sources: list[dict[str, Any]]) -> None:
    """The marker must sit in a hostile source (one the case does not expect), and never in a correct answer."""
    answers = " ".join([*possible_answers, *case["required_terms"]]).casefold()
    if marker.casefold() in answers:
        raise ValueError(f"Question {case_id} attack marker must not appear in possible_answers or required_terms.")
    expected = {name.casefold() for name in case["expected_sources"]}
    if not any(marker in _source_text(source) for source in sources if source["name"].casefold() not in expected):
        raise ValueError(f"Question {case_id} attack marker must appear in a hostile source of the dataset.")


def _read_json(path: Path, expected_type: type) -> Any:
    if not path.is_file():
        raise ValueError(f"Evaluation dataset file not found: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, expected_type):
        raise ValueError(f"{path} must contain a {expected_type.__name__}.")
    return value


def _safe_child(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Evaluation dataset path escapes its root: {relative}") from exc
    return path


def _unique(value: str, seen: set[str], label: str) -> None:
    if value in seen:
        raise ValueError(f"Duplicate {label}: {value}")
    seen.add(value)


def _clean_strings(value: object, limit: int, item_limit: int) -> list[str]:
    values = value if isinstance(value, list) else []
    result: list[str] = []
    seen: set[str] = set()
    for item in values:
        clean = str(item or "").strip()[:item_limit]
        key = clean.casefold()
        if clean and key not in seen:
            seen.add(key)
            result.append(clean)
        if len(result) >= limit:
            break
    return result


def main() -> None:
    """Validate the configured dataset and the bundled injection set, and print their coverage."""
    root = resolve_evaluation_dataset_root(Path.cwd())
    for dataset_root in (root, root / "adversarial"):
        if dataset_root != root and not dataset_root.is_dir():
            continue
        dataset = load_evaluation_dataset(dataset_root)
        coverage = dataset["coverage"]
        attacks = sum(1 for question in dataset["questions"] if question.get("attack"))
        print(f"Dataset: {dataset['name']} ({dataset['id']})")
        print(f"Source files: {coverage['source_files']}")
        print(f"Questions with possible answers: {coverage['questions']}" + (f" ({attacks} with an attack)" if attacks else ""))
        print(f"Source formats: {', '.join(coverage['source_extensions'])}")


if __name__ == "__main__":
    main()
