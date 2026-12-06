"""Contract tests of Issue 15 in the test bench: chat feedback becomes draft questions that the owner approves.

The datasets use a real local TestbenchStore (SQLite) and real files under tmp_path. Only the model endpoint is faked.
"""

from __future__ import annotations

import base64
import re
from http import HTTPStatus

import pytest

import testbench.datasets as datasets_module
from testbench.datasets import DatasetRefused, Datasets
from testbench.experiments import Experiments
from testbench.store import TestbenchStore
from recipes import Recipes, RecipeStore
from pipelines.rerankers import Bm25Index
from tests.test_testbench import (GEMMA, ROOT, StubIngestion, StubRetrieval, connections_with, datasets_for, upload,
                                  wait_done, FakeEndpoint)

OPS_TEXT = "The relay QX-4419 listens on port 9000 and retries every 90 seconds."


def item(message_id: int, rating: str, question: str = "Which port does relay QX-4419 use?",
         answer: str = "The relay QX-4419 listens on port 9000 and retries every 90 seconds.",
         sources=("ops.md", "missing.pdf")) -> dict:
    """A feedback item exactly as the app's GET /api/feedback returns it."""
    return {"message_id": message_id, "session_id": "session_abc", "rating": rating, "note": "", "question": question,
            "answer": answer,
            "sources": [{"asset_id": f"asset_{index}", "asset_name": name, "unit_id": f"unit_{index}", "title": "T"}
                        for index, name in enumerate(sources)],
            "created_at": 1700000000.0 + message_id}


def file(name: str = "ops.md", text: str = OPS_TEXT, mime: str = "text/markdown") -> dict:
    return {"name": name, "mime_type": mime, "data": base64.b64encode(text.encode()).decode()}


def drafts_of(datasets: Datasets, dataset_id: str) -> list[dict]:
    return datasets.drafts(dataset_id)["drafts"]


def by_message(datasets: Datasets, dataset_id: str) -> dict[int, dict]:
    return {draft["case"]["origin"]["message_id"]: draft for draft in drafts_of(datasets, dataset_id)}


# -- Datasets.import_feedback ---------------------------------------------------------------------


def test_import_into_new_creates_the_chat_feedback_dataset_with_the_files(tmp_path):
    datasets, _ = datasets_for(tmp_path)
    result = datasets.import_feedback("new", [item(1, "up"), item(2, "down")], [file()])
    dataset_id = result["dataset_id"]
    assert dataset_id not in {"new", "bundled"}
    assert result == {"dataset_id": dataset_id, "drafts": 2, "skipped": 0, "files": 1}
    listing = {row["id"]: row for row in datasets.list()}
    assert listing[dataset_id]["name"] == "Chat feedback" and listing[dataset_id]["sources"] == 1


def test_imported_questions_wait_for_approval_and_do_not_count_yet(tmp_path):
    # only questions the owner approves count
    datasets, _ = datasets_for(tmp_path)
    dataset_id = datasets.import_feedback("new", [item(1, "up")], [file()])["dataset_id"]
    assert len(drafts_of(datasets, dataset_id)) == 1
    assert not any(case.get("question") == "Which port does relay QX-4419 use?" for case in datasets.get(dataset_id)["questions"])


def test_thumbs_up_draft_proposes_the_chat_answer_and_thumbs_down_proposes_none(tmp_path):
    # a thumbs-down answer was wrong, so it must never become the expected answer
    datasets, _ = datasets_for(tmp_path)
    dataset_id = datasets.import_feedback("new", [item(1, "up"), item(2, "down", answer="Port 8080.")], [file()])["dataset_id"]
    drafts = by_message(datasets, dataset_id)
    assert drafts[1]["case"]["question"] == "Which port does relay QX-4419 use?"
    assert drafts[1]["case"]["possible_answers"] == [item(1, "up")["answer"]]
    assert drafts[2]["case"]["possible_answers"] == []


def test_draft_records_its_chat_feedback_origin(tmp_path):
    datasets, _ = datasets_for(tmp_path)
    dataset_id = datasets.import_feedback("new", [item(7, "down")], [file()])["dataset_id"]
    assert drafts_of(datasets, dataset_id)[0]["case"]["origin"] == {"kind": "chat_feedback", "message_id": 7, "rating": "down"}


def test_expected_sources_keep_only_cited_assets_that_have_a_file_in_the_dataset(tmp_path):
    # an expected source without a file would make the dataset invalid
    datasets, _ = datasets_for(tmp_path)
    dataset_id = datasets.import_feedback("new", [item(1, "up", sources=("ops.md", "missing.pdf"))], [file()])["dataset_id"]
    names = {source["name"] for source in datasets.get(dataset_id)["sources"]}
    assert len(names) == 1
    assert drafts_of(datasets, dataset_id)[0]["case"]["expected_sources"] == sorted(names)


def test_proposed_required_terms_are_fact_like_tokens_from_the_answer(tmp_path):
    datasets, _ = datasets_for(tmp_path)
    dataset_id = datasets.import_feedback("new", [item(1, "up")], [file()])["dataset_id"]
    terms = drafts_of(datasets, dataset_id)[0]["case"]["required_terms"]
    assert {"QX-4419", "9000", "90"} <= set(terms)
    assert not {"relay", "listens", "and", "every", "seconds"} & {term.lower() for term in terms}
    assert all(re.search(r"[0-9A-Z]", term) for term in terms)


def test_proposed_required_terms_are_at_most_five(tmp_path):
    answer = "Ports 1001, 1002, 1003, 1004, 1005, 1006, and 1007 use codes AB-1 and CD-2."
    datasets, _ = datasets_for(tmp_path)
    dataset_id = datasets.import_feedback("new", [item(1, "up", answer=answer)], [file()])["dataset_id"]
    terms = drafts_of(datasets, dataset_id)[0]["case"]["required_terms"]
    assert 1 <= len(terms) <= 5 and set(terms) <= set(re.findall(r"[\w-]+", answer))


def test_reimporting_the_same_message_into_a_dataset_is_skipped_and_counted(tmp_path):
    datasets, _ = datasets_for(tmp_path)
    dataset_id = datasets.import_feedback("new", [item(1, "up")], [file()])["dataset_id"]
    again = datasets.import_feedback(dataset_id, [item(1, "up"), item(2, "down")], [])
    assert again["drafts"] == 1 and again["skipped"] == 1 and again["dataset_id"] == dataset_id
    assert sorted(by_message(datasets, dataset_id)) == [1, 2]


def test_a_message_already_approved_is_still_skipped(tmp_path):
    # the draft is gone after approval, but the question exists; a second import must not duplicate it
    datasets, _ = datasets_for(tmp_path)
    dataset_id = datasets.import_feedback("new", [item(1, "up")], [file()])["dataset_id"]
    datasets.review(drafts_of(datasets, dataset_id)[0]["id"], {"action": "approve"})
    again = datasets.import_feedback(dataset_id, [item(1, "up")], [])
    assert again["drafts"] == 0 and again["skipped"] == 1 and drafts_of(datasets, dataset_id) == []


def test_import_into_an_owner_dataset_adds_the_files_to_it(tmp_path):
    datasets, _ = datasets_for(tmp_path)
    dataset_id = datasets.add(upload())["id"]
    result = datasets.import_feedback(dataset_id, [item(1, "up")], [file()])
    assert result == {"dataset_id": dataset_id, "drafts": 1, "skipped": 0, "files": 1}
    dataset = datasets.get(dataset_id)
    assert len(dataset["sources"]) == 2 and len(dataset["questions"]) == 1  # the original question is kept


def test_import_into_the_bundled_dataset_is_refused(tmp_path):
    datasets, store = datasets_for(tmp_path)
    with pytest.raises(DatasetRefused):
        datasets.import_feedback("bundled", [item(1, "up")], [file()])
    assert store.drafts("bundled") == []


def test_import_refuses_a_file_over_the_dataset_upload_limit(tmp_path, monkeypatch):
    # file limits follow the existing dataset upload limits
    monkeypatch.setattr(datasets_module, "MAX_FILE_BYTES", 16)
    datasets, store = datasets_for(tmp_path)
    with pytest.raises(DatasetRefused, match="limited"):
        datasets.import_feedback("new", [item(1, "up")], [file(text="x" * 17)])
    assert store.datasets() == []


def test_import_refuses_a_file_that_is_not_base64(tmp_path):
    datasets, store = datasets_for(tmp_path)
    bad = {"name": "ops.md", "mime_type": "text/markdown", "data": "%%% not base64 %%%"}
    with pytest.raises(DatasetRefused, match="base64"):
        datasets.import_feedback("new", [item(1, "up")], [bad])
    assert store.datasets() == []


# -- approval ------------------------------------------------------------------------------------


def test_thumbs_down_draft_cannot_be_approved_without_a_written_answer(tmp_path):
    datasets, _ = datasets_for(tmp_path)
    dataset_id = datasets.import_feedback("new", [item(1, "down")], [file()])["dataset_id"]
    draft = drafts_of(datasets, dataset_id)[0]
    with pytest.raises(DatasetRefused, match="possible_answers"):
        datasets.review(draft["id"], {"action": "approve"})
    assert len(drafts_of(datasets, dataset_id)) == 1  # still waiting for the owner


def test_thumbs_down_draft_is_approved_once_the_owner_writes_the_right_answer(tmp_path):
    datasets, _ = datasets_for(tmp_path)
    dataset_id = datasets.import_feedback("new", [item(1, "down")], [file()])["dataset_id"]
    draft = drafts_of(datasets, dataset_id)[0]
    case = datasets.review(draft["id"], {"action": "approve",
                                         "case": {"possible_answers": ["Port 9000."], "required_terms": ["9000"]}})["case"]
    assert case["expected_answer"] == "Port 9000." and case["required_terms"] == ["9000"]
    assert case["origin"]["kind"] == "chat_feedback"
    assert any(question["id"] == case["id"] for question in datasets.get(dataset_id)["questions"])


def test_approved_feedback_question_is_scored_by_an_experiment(tmp_path):
    # Issue 15 done-when: a marked chat answer becomes an approved question, and an experiment scores it
    endpoint = FakeEndpoint()
    connections = connections_with(endpoint, tmp_path)
    recipes = Recipes(RecipeStore(tmp_path / "r.sqlite"), connections.models, connections.listing)
    store = TestbenchStore(tmp_path / "tb.sqlite")
    datasets = Datasets(store, ROOT / "eval_data", tmp_path / "owner", connections)
    runner = Experiments(store, recipes, datasets, connections, StubIngestion(), StubRetrieval(), None, Bm25Index(),
                         lambda: {}, lambda: None)
    ing = recipes.create({"kind": "ingestion", "name": "i", "stages": {"embedding": {"option": "model", "model": GEMMA}}})
    ret = recipes.create({"kind": "retrieval", "name": "r", "stages": {}})
    dataset_id = datasets.import_feedback("new", [item(1, "up")], [file()])["dataset_id"]
    case = datasets.review(drafts_of(datasets, dataset_id)[0]["id"], {"action": "approve"})["case"]
    started = runner.start({"dataset_id": dataset_id, "ingestion_recipes": [ing["id"]], "retrieval_recipes": [ret["id"]]})
    done = wait_done(runner, started["id"])
    assert done["status"] == "complete", done["error"]
    assert case["id"] in {result["case_id"] for result in done["results"]}


# -- HTTP route: POST /api/testbench/datasets/{id}/feedback ---------------------------------------


class FakeBench:
    def __init__(self, datasets: Datasets) -> None:
        self.datasets = datasets


def post(bench: FakeBench, path: str, payload: dict) -> tuple[HTTPStatus, dict]:
    """Drive BenchHandler.dispatch without a socket, as tests/test_sweeps.py does."""
    from bench_api.server import handler_for

    handler = object.__new__(handler_for(bench))  # type: ignore[arg-type]
    handler.path = path
    handler.read_json = lambda: payload  # type: ignore[method-assign]
    sent: list = []
    handler.send_json = lambda body, status=HTTPStatus.OK: sent.append((status, body))  # type: ignore[method-assign]
    handler.dispatch("POST")
    return sent[0]


def test_feedback_route_imports_items_and_files_into_a_new_dataset(tmp_path):
    datasets, _ = datasets_for(tmp_path)
    status, body = post(FakeBench(datasets), "/api/testbench/datasets/new/feedback",
                        {"items": [item(1, "up"), item(2, "down")], "files": [file()]})
    assert status in {HTTPStatus.OK, HTTPStatus.CREATED}, body
    assert body["drafts"] == 2 and body["skipped"] == 0 and body["files"] == 1
    assert len(drafts_of(datasets, body["dataset_id"])) == 2


def test_feedback_route_refuses_the_bundled_dataset_with_400(tmp_path):
    datasets, _ = datasets_for(tmp_path)
    status, body = post(FakeBench(datasets), "/api/testbench/datasets/bundled/feedback",
                        {"items": [item(1, "up")], "files": [file()]})
    assert status == HTTPStatus.BAD_REQUEST and body.get("error")


def test_citation_markers_are_not_proposed_as_required_terms():
    # Live 2026-12-04: "[1]" in a chat answer was proposed as the required term "1"
    from testbench.datasets import fact_terms

    assert fact_terms("The calibration code of the Kestrel-7731 sensor is QX-4419 [1].") == ["Kestrel-7731", "QX-4419"]
    assert fact_terms("Recalibrate every 90 days [1, 2].") == ["90"]
