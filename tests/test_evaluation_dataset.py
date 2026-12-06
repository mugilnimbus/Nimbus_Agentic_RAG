from __future__ import annotations

from pathlib import Path

from docx import Document
from pypdf import PdfReader

from storage import DataServices, RuntimeStore
from testbench.dataset_format import load_evaluation_dataset, resolve_evaluation_dataset_root


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "eval_data"


def test_evaluation_dataset_root_supports_private_relative_and_absolute_paths(
    monkeypatch, tmp_path: Path
):
    monkeypatch.setenv("EVAL_DATASET_PATH", "eval_data/private")
    assert resolve_evaluation_dataset_root(tmp_path) == (
        tmp_path / "eval_data" / "private"
    ).resolve()
    absolute = tmp_path / "external-eval"
    monkeypatch.setenv("EVAL_DATASET_PATH", str(absolute))
    assert resolve_evaluation_dataset_root(tmp_path) == absolute.resolve()


def test_wide_evaluation_dataset_contains_sources_and_possible_answers():
    dataset = load_evaluation_dataset(DATASET_ROOT)

    assert dataset["coverage"] == {
        "source_files": 24,
        "questions": 61,
        "source_extensions": [
            ".csv", ".docx", ".html", ".jsonl", ".md", ".pdf", ".py", ".sql",
            ".txt", ".yaml",
        ],
    }
    assert all(source["source_path"].is_file() for source in dataset["sources"])
    assert all(question["possible_answers"] for question in dataset["questions"])
    assert all(question["expected_sources"] for question in dataset["questions"])
    assert all(question["required_terms"] for question in dataset["questions"])


def test_binary_evaluation_fixtures_are_extractable_and_contain_expected_facts():
    docx = Document(DATASET_ROOT / "sources" / "16_release_brief.docx")
    docx_text = "\n".join(
        [paragraph.text for paragraph in docx.paragraphs]
        + [cell.text for table in docx.tables for row in table.rows for cell in row.cells]
    )
    assert "14 October 2027" in docx_text
    assert "Mira Chen" in docx_text
    assert "0.73" in docx_text

    reader = PdfReader(DATASET_ROOT / "sources" / "17_field_guide.pdf")
    pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "160 operating hours" in pdf_text
    assert "BRL-160" in pdf_text
    assert "42 N m" in pdf_text


























def test_evaluation_storage_names_are_distinct_from_primary():
    primary = DataServices()
    evaluation = DataServices(
        pg_dsn="postgresql://nimbus:nimbus@127.0.0.1:5432/nimbus_eval",
        minio_bucket="nimbus-eval-files",
        qdrant_metadata_collection="nimbus_eval_metadata",
        qdrant_detail_collection="nimbus_eval_details",
        graph_label_prefix="Eval",
        namespace="evaluation",
    )

    assert evaluation.pg_dsn != primary.pg_dsn
    assert evaluation.minio_bucket != primary.minio_bucket
    assert evaluation.qdrant_metadata_collection != primary.qdrant_metadata_collection
    assert evaluation.qdrant_detail_collection != primary.qdrant_detail_collection
    assert evaluation.graph_label_prefix == "Eval"
    assert evaluation.namespace == "evaluation"


def test_evaluation_history_clear_cannot_touch_primary_runtime(tmp_path: Path):
    primary = RuntimeStore(tmp_path / "runtime.sqlite")
    evaluation = RuntimeStore(tmp_path / "evaluation-runtime.sqlite")
    primary_session = primary.create_session("Primary")
    evaluation.create_session("Evaluation")
    primary.create_job("ingest", "Primary job")
    evaluation.create_job("ingest", "Evaluation job")

    evaluation.clear_operational_data()

    assert primary.session(primary_session["id"])["title"] == "Primary"
    assert len(primary.jobs()) == 1
    assert evaluation.sessions() == []
    assert evaluation.jobs() == []




