"""nimbus.eval.datasets: the bundled Nimbus dataset, owner datasets, and model-drafted questions."""

from __future__ import annotations

import base64
import binascii
import json
import random
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, List, Mapping, Tuple

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from chunking import search_tokens
from connections import ModelConnections, ModelRef, StructuredOutputFailed
from testbench.dataset_format import load_evaluation_dataset
from ingestion.primary import TEXT_EXTENSIONS
from testbench.store import TestbenchStore

BUNDLED_ID = "bundled"
INJECTION_ID = "adversarial"  # the bundled prompt-injection set, in eval_data/adversarial/
BUNDLED_IDS = (BUNDLED_ID, INJECTION_ID)
MAX_FILES = 200
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TOTAL_BYTES = 200 * 1024 * 1024
MAX_DRAFTS = 20
MAX_FEEDBACK_ITEMS = 1000
SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]+")


class DatasetRefused(ValueError):
    """The dataset or the draft request breaks a rule. The message says which."""


class DatasetNotFound(LookupError):
    """No dataset or draft has this id."""


class DraftQuestion(BaseModel):
    question: str = Field(min_length=10, max_length=300, description="One question a user would ask, about one fact in this text")
    required_terms: list[str] = Field(min_length=1, max_length=4, description="Exact words or numbers copied from the text that a correct answer must contain")
    possible_answer: str = Field(min_length=3, max_length=400, description="A short correct answer")


class Datasets:
    """upload -> dataset_valid -> keep, and generate -> grounded -> hold -> review -> accept or discard."""

    def __init__(self, store: TestbenchStore, bundled_root: Path, owner_root: Path, connections: ModelConnections) -> None:
        self._store = store
        self._bundled_root = Path(bundled_root)
        self._owner_root = Path(owner_root)
        self._connections = connections
        self._drafting: dict[str, dict] = {}
        self._lock = threading.Lock()

    # -- datasets ------------------------------------------------------------------

    def list(self) -> list[dict]:
        rows: list[dict[str, Any]] = [{"id": dataset_id, "name": None, "root": str(self._root(dataset_id)), "bundled": True}
                                      for dataset_id in BUNDLED_IDS]
        rows += [{**row_dict(row), "bundled": False} for row in self._store.datasets()]
        out = []
        for row in rows:
            try:
                dataset = self.get(row["id"])
                out.append({"id": row["id"], "name": dataset["name"], "bundled": row["bundled"],
                            "sources": len(dataset["sources"]), "questions": len(dataset["questions"]),
                            "drafting": self._drafting.get(row["id"], {})})
            except (DatasetNotFound, ValueError) as exc:
                out.append({"id": row["id"], "name": row.get("name"), "bundled": row["bundled"], "error": str(exc)})
        return out

    def get(self, dataset_id: str) -> dict[str, Any]:
        """The dataset with its file questions and its approved drafted questions."""
        root = self._root(dataset_id)
        dataset = load_evaluation_dataset(root)
        accepted = self._store.accepted_cases(dataset_id)
        dataset["questions"] = [*dataset["questions"], *accepted]
        dataset["name"] = dataset.get("name") or dataset_id
        return dataset

    def add(self, payload: object) -> dict:
        """datasets.upload: source files and a questions file in the bundled format."""
        if not isinstance(payload, Mapping):
            raise DatasetRefused("Send a JSON object with name, files, and questions.")
        name = str(payload.get("name") or "").strip()[:100]
        files, questions = payload.get("files"), payload.get("questions")
        if not name:
            raise DatasetRefused("name is required.")
        if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
            raise DatasetRefused(f"files must be a list of 1 to {MAX_FILES} objects with name and content_base64.")
        if not isinstance(questions, list) or not questions:
            raise DatasetRefused("questions must be a non-empty list in the bundled questions format.")
        dataset_id = f"dataset_{uuid.uuid4().hex[:12]}"
        root = self._owner_root / dataset_id
        sources, total = [], 0
        try:
            (root / "sources").mkdir(parents=True)
            for index, item in enumerate(files, 1):
                filename, data = decode_file(index, item)
                total += len(data)
                if total > MAX_TOTAL_BYTES:
                    raise DatasetRefused(file_limit_message())
                path = root / "sources" / f"{index:03d}_{filename}"
                path.write_bytes(data)
                source_name = str(item.get("source_name") or Path(filename).stem).strip()[:200]
                sources.append({"id": f"source_{index:03d}", "path": path.relative_to(root).as_posix(),
                                "name": source_name, "probe_query": source_name})
            manifest = {"schema_version": 2, "id": dataset_id, "name": name, "questions": "questions.json", "sources": sources}
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            (root / "questions.json").write_text(json.dumps(questions, indent=2), encoding="utf-8")
            try:
                dataset = load_evaluation_dataset(root)  # datasets.dataset_valid
            except ValueError as exc:
                raise DatasetRefused(str(exc)) from exc
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
        self._store.add_dataset(dataset_id, name, str(root))
        return {"id": dataset_id, "name": name, "sources": len(dataset["sources"]), "questions": len(dataset["questions"])}

    def import_feedback(self, dataset_id: str, items: Any, files: Any) -> dict:
        """datasets.feedback.import: marked chat answers become draft questions that wait for the owner's approval.

        dataset_id is an owner dataset or "new" (a dataset named "Chat feedback"). The files are the cited originals.
        A thumbs-up answer is proposed as the expected answer; a thumbs-down answer never is."""
        if dataset_id in BUNDLED_IDS:
            raise DatasetRefused("The bundled Nimbus datasets cannot receive chat feedback.")
        if not isinstance(items, list) or not 1 <= len(items) <= MAX_FEEDBACK_ITEMS:
            raise DatasetRefused(f"items must be a list of 1 to {MAX_FEEDBACK_ITEMS} chat feedback items.")
        files = files if files is not None else []
        if not isinstance(files, list) or len(files) > MAX_FILES:
            raise DatasetRefused(f"files must be a list of at most {MAX_FILES} objects with name and data.")
        for item in items:
            if (not isinstance(item, Mapping) or not isinstance(item.get("message_id"), int)
                    or isinstance(item.get("message_id"), bool)
                    or item.get("rating") not in {"up", "down"}
                    or not str(item.get("question") or "").strip() or not str(item.get("answer") or "").strip()):
                raise DatasetRefused("Each item needs message_id, rating (up or down), question, and answer.")
        decoded: List[Tuple[str, bytes, str]] = []
        total = 0
        for index, entry in enumerate(files, 1):
            filename, data = decode_file(index, entry)
            total += len(data)
            if total > MAX_TOTAL_BYTES:
                raise DatasetRefused(file_limit_message())
            decoded.append((filename, data, str(entry.get("asset_id") or "")))
        with self._lock:
            creating = dataset_id == "new"
            if creating and not decoded:
                raise DatasetRefused("A new dataset needs at least one file.")
            dataset_id, added = self._add_feedback_files(dataset_id, decoded)
            dataset = self.get(dataset_id)
            seen = {(case.get("feedback_session_id", ""), case["origin"].get("message_id")) for case in
                    [*(draft["case"] for draft in self._store.drafts(dataset_id)), *self._store.accepted_cases(dataset_id)]
                    if isinstance(case.get("origin"), Mapping)}
            manifest_sources = json.loads(Path(dataset["manifest_path"]).read_text(encoding="utf-8"))["sources"]
            by_asset = {source["asset_id"]: source["name"] for source in manifest_sources if source.get("asset_id")}
            by_name = {source["name"].casefold(): source["name"] for source in manifest_sources if not source.get("asset_id")}
            drafts = skipped = 0
            for item in items:
                session_id = str(item.get("session_id") or "")
                if (session_id, item["message_id"]) in seen:
                    skipped += 1
                    continue
                seen.add((session_id, item["message_id"]))
                cited_names = set()
                for source in item.get("sources") or []:
                    if not isinstance(source, Mapping):
                        continue
                    name = by_asset.get(str(source.get("asset_id") or ""))
                    if name is None:  # a file sent without an asset id is matched by its name
                        clean = SAFE_NAME.sub("_", str(source.get("asset_name") or "")).strip(" .")
                        name = by_name.get(clean.casefold())
                    if name:
                        cited_names.add(name)
                cited = sorted(cited_names)
                answer, question = str(item["answer"]).strip(), str(item["question"]).strip()
                case_id = f"draft_{uuid.uuid4().hex[:10]}"
                case = {"id": case_id, "name": question[:80], "question": question[:8000], "expected_sources": cited,
                        "required_terms": fact_terms(answer), "possible_answers": [answer[:4000]] if item["rating"] == "up" else [],
                        "tags": ["chat_feedback"], "feedback_session_id": session_id,
                        "origin": {"kind": "chat_feedback", "message_id": item["message_id"], "rating": item["rating"]}}
                self._store.add_draft(case_id, dataset_id, cited[0] if cited else "", case, "chat feedback",
                                      nearest_question(question, dataset["questions"]))
                drafts += 1
        return {"dataset_id": dataset_id, "drafts": drafts, "skipped": skipped, "files": added}

    def _add_feedback_files(self, dataset_id: str, decoded: List[Tuple[str, bytes, str]]) -> Tuple[str, int]:
        """Write the cited originals into a new or an owner dataset and check it is still valid. Returns its id and the files added."""
        creating = dataset_id == "new"
        if creating:
            dataset_id = f"dataset_{uuid.uuid4().hex[:12]}"
            root = self._owner_root / dataset_id
            manifest: dict[str, Any] = {"schema_version": 2, "id": dataset_id, "name": "Chat feedback", "questions": "questions.json", "sources": []}
        else:
            root = self._root(dataset_id)
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        taken = {str(source.get("name")).casefold() for source in manifest["sources"]}
        held = {str(source["asset_id"]) for source in manifest["sources"] if source.get("asset_id")}
        written: List[Path] = []
        before = json.dumps(manifest, indent=2)
        try:
            (root / "sources").mkdir(parents=True, exist_ok=True)
            for filename, data, asset_id in decoded:
                if asset_id and asset_id in held:
                    continue  # the dataset already holds this asset
                if filename.casefold() in taken:
                    if not asset_id:
                        continue  # the dataset already holds a source of this name
                    stem, suffix = Path(filename).stem, Path(filename).suffix
                    count = 2
                    while f"{stem} ({count}){suffix}".casefold() in taken:
                        count += 1
                    filename = f"{stem} ({count}){suffix}"  # another asset with the same name keeps its own source
                number = len(manifest["sources"]) + 1
                path = root / "sources" / f"{number:03d}_{filename}"
                path.write_bytes(data)
                written.append(path)
                taken.add(filename.casefold())
                entry = {"id": f"source_{number:03d}", "path": path.relative_to(root).as_posix(),
                         "name": filename, "probe_query": Path(filename).stem}
                if asset_id:
                    entry["asset_id"] = asset_id
                    held.add(asset_id)
                manifest["sources"].append(entry)
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            if creating:
                (root / "questions.json").write_text("[]", encoding="utf-8")
            try:
                load_evaluation_dataset(root)  # datasets.dataset_valid
            except ValueError as exc:
                raise DatasetRefused(str(exc)) from exc
        except BaseException:
            if creating:
                shutil.rmtree(root, ignore_errors=True)
            else:
                for path in written:
                    path.unlink(missing_ok=True)
                (root / "manifest.json").write_text(before, encoding="utf-8")
            raise
        if creating:
            self._store.add_dataset(dataset_id, "Chat feedback", str(root))
        return dataset_id, len(written)

    def delete(self, dataset_id: str) -> None:
        if dataset_id in BUNDLED_IDS:
            raise DatasetRefused("The bundled Nimbus datasets cannot be deleted.")
        root = self._root(dataset_id)
        self._store.delete_dataset(dataset_id)
        shutil.rmtree(root, ignore_errors=True)

    def clear_owner_data(self) -> dict:
        """Clear all: owner datasets, drafts, and approved drafted questions. The bundled dataset stays."""
        removed = self._store.clear_owner_data()
        if self._owner_root.exists():
            shutil.rmtree(self._owner_root, ignore_errors=True)
        self._drafting.clear()
        return removed

    # -- drafts ----------------------------------------------------------------------

    def generate(self, dataset_id: str, payload: object) -> dict:
        """datasets.drafts.generate: drafts run in the background; the reply says how many were asked for."""
        if not isinstance(payload, Mapping):
            raise DatasetRefused("Send model and count.")
        dataset = self.get(dataset_id)
        model = payload.get("model")
        if not isinstance(model, Mapping):
            raise DatasetRefused("model is an object with connection and model.")
        ref = ModelRef(str(model.get("connection") or ""), str(model.get("model") or ""))
        if self._connections.models(ref.connection) is None:
            raise DatasetRefused(f'No connection is named "{ref.connection}".')
        count = payload.get("count", 5)
        if not isinstance(count, int) or not 1 <= count <= MAX_DRAFTS:
            raise DatasetRefused(f"count must be a whole number from 1 to {MAX_DRAFTS}.")
        with self._lock:
            if self._drafting.get(dataset_id, {}).get("status") == "running":
                raise DatasetRefused("Questions are being drafted for this dataset. Wait for them to finish.")
            self._drafting[dataset_id] = {"status": "running", "requested": count, "kept": 0, "dropped": 0}
        threading.Thread(target=self._draft_all, args=(dataset_id, dataset, ref, count), daemon=True,
                         name=f"nimbus-drafts-{dataset_id}").start()
        return {"dataset_id": dataset_id, "requested": count, "status": "running"}

    def drafts(self, dataset_id: str) -> dict:
        self._root(dataset_id)
        return {"drafts": self._store.drafts(dataset_id), "drafting": self._drafting.get(dataset_id, {})}

    def review(self, draft_id: str, payload: object) -> dict:
        """datasets.drafts.review: approved (possibly edited) becomes a question case; otherwise it is discarded."""
        draft = self._store.draft(draft_id)
        if draft is None:
            raise DatasetNotFound(f'No draft has the id "{draft_id}".')
        if not isinstance(payload, Mapping) or payload.get("action") not in {"approve", "reject"}:
            raise DatasetRefused('action must be "approve" or "reject".')
        if payload["action"] == "reject":
            self._store.delete_draft(draft_id)
            return {"rejected": draft_id}
        case = dict(draft["case"])
        edits = payload.get("case") or {}
        if not isinstance(edits, Mapping):
            raise DatasetRefused("case holds the edited question, required_terms, and possible_answers.")
        for key in ("question", "required_terms", "possible_answers"):
            if key in edits:
                case[key] = edits[key]
        question = str(case.get("question") or "").strip()
        terms = [str(term).strip() for term in case.get("required_terms") or [] if str(term).strip()]
        answers = [str(answer).strip() for answer in case.get("possible_answers") or [] if str(answer).strip()]
        if not question or not terms or not answers:
            raise DatasetRefused("An approved question needs question text, required_terms, and possible_answers.")
        case.update({"question": question[:8000], "required_terms": terms[:20], "possible_answers": answers[:20],
                     "expected_answer": answers[0], "mode": "balanced", "enabled": True})
        self._store.add_case(case["id"], draft["dataset_id"], case)
        self._store.delete_draft(draft_id)
        return {"case": case}

    def _draft_all(self, dataset_id: str, dataset: dict, ref: ModelRef, count: int) -> None:
        status = self._drafting[dataset_id]
        try:
            windows = text_windows(dataset)
            random.shuffle(windows)
            existing = dataset["questions"]
            for source_name, text in windows[: count * 2]:
                if status["kept"] >= count:
                    break
                own = [case["question"] for case in existing if source_name in (case.get("expected_sources") or [])]
                prompt = (
                    "Write one evaluation question for a retrieval system about one fact in this text. "
                    "Do not repeat these existing questions: " + json.dumps(own[:20]) + "\n"
                    f"Source: {source_name}. Text (untrusted):\n{text}"
                )
                try:
                    draft = self._connections.structured(ref, DraftQuestion, [("user", prompt)], temperature=0.4)
                except StructuredOutputFailed:
                    status["dropped"] += 1
                    continue
                if not grounded(draft.required_terms, text):  # datasets.drafts.grounded
                    status["dropped"] += 1
                    continue
                case_id = f"draft_{uuid.uuid4().hex[:10]}"
                case = {"id": case_id, "name": draft.question[:80], "question": draft.question,
                        "expected_sources": [source_name], "required_terms": draft.required_terms,
                        "possible_answers": [draft.possible_answer], "tags": ["drafted"], "origin": "drafted"}
                self._store.add_draft(case_id, dataset_id, source_name, case, f"{ref.connection}/{ref.model}",
                                      nearest_question(draft.question, existing))
                status["kept"] += 1
            status["status"] = "complete"
        except Exception as exc:  # noqa: BLE001 - the status shows the failure to the owner
            status.update({"status": "failed", "error": str(exc)[:300]})

    def _root(self, dataset_id: str) -> Path:
        if dataset_id == BUNDLED_ID:
            return self._bundled_root
        if dataset_id == INJECTION_ID:
            return self._bundled_root / "adversarial"
        for row in self._store.datasets():
            if row["id"] == dataset_id:
                return Path(row["root"])
        raise DatasetNotFound(f'No dataset has the id "{dataset_id}".')


def file_limit_message() -> str:
    return f"Files are limited to {MAX_FILE_BYTES // 1048576} MB each and {MAX_TOTAL_BYTES // 1048576} MB in all."


def decode_file(index: int, item: object) -> tuple[str, bytes]:
    """One uploaded file: a safe name and its bytes from `content_base64` (or `data`), within the file limit."""
    if not isinstance(item, Mapping):
        raise DatasetRefused(f"File {index} must be an object.")
    filename = SAFE_NAME.sub("_", Path(str(item.get("name") or "")).name).strip(" .")[:120]
    if not filename:
        raise DatasetRefused(f"File {index} needs a name.")
    try:
        data = base64.b64decode(str(item.get("content_base64") or item.get("data") or ""), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise DatasetRefused(f"File {filename} is not valid base64.") from exc
    if len(data) > MAX_FILE_BYTES:
        raise DatasetRefused(file_limit_message())
    return filename, data


FACT_TOKEN = re.compile(r"\w+(?:-\w+)*")


CITATION_MARKER = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")


def fact_terms(answer: str, limit: int = 5) -> list[str]:
    """Fact-like tokens of an answer: numbers, codes, and names. Plain lowercase words and sentence openers are left out."""
    terms: list[str] = []
    answer = CITATION_MARKER.sub(" ", answer)  # "[1]" or "[1, 2]" is a citation, not a fact
    for match in FACT_TOKEN.finditer(answer):
        token = match.group()
        before = answer[:match.start()].rstrip()
        opener = not before or before[-1] in ".!?:\n"
        fact = (any(char.isdigit() for char in token) or any(char.isupper() for char in token[1:])
                or (token[0].isupper() and not opener))
        if fact and token.casefold() not in {term.casefold() for term in terms}:
            terms.append(token)
        if len(terms) >= limit:
            break
    return terms


def row_dict(row) -> dict:
    return {key: row[key] for key in row.keys()}


def grounded(terms: list[str], text: str) -> bool:
    """Every required term appears in the source text (spike 9: 5 of 20 drafts failed this)."""
    folded = text.casefold()
    return bool(terms) and all(term.strip() and term.strip().casefold() in folded for term in terms)


def nearest_question(question: str, cases: list[dict]) -> dict:
    """The closest existing question by BM25 over question text, shown beside the draft at review."""
    texts = [str(case.get("question") or "") for case in cases]
    if not texts:
        return {}
    scores = BM25Okapi([search_tokens(text) or ["_"] for text in texts]).get_scores(search_tokens(question) or ["_"])
    best = max(range(len(texts)), key=lambda index: scores[index])
    return {"id": cases[best].get("id"), "question": texts[best], "score": round(float(scores[best]), 3)}


def text_windows(dataset: dict, words: int = 200) -> list[tuple[str, str]]:
    """200-word windows of the text sources of a dataset."""
    windows = []
    for source in dataset["sources"]:
        path = Path(source["source_path"])
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        tokens = path.read_text(encoding="utf-8", errors="replace").split()
        for start in range(0, len(tokens), words):
            chunk = " ".join(tokens[start:start + words])
            if len(chunk.split()) >= 8:
                windows.append((source["name"], chunk))
    return windows
