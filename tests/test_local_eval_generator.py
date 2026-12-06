from pathlib import Path

from scripts.generate_local_eval_dataset import (
    SourceDocument,
    evidence_match_type,
    stratified_sample,
)


def source(source_id: str, path: str, size: int) -> SourceDocument:
    return SourceDocument(
        source_id=source_id,
        relative_path=path,
        output_path=f"sources/{path}",
        name=Path(path).stem,
        checksum=source_id,
        text="Grounded source text.",
        challenge="direct_fact",
        size_bytes=size,
    )


def test_evidence_alignment_accepts_normalized_spans_and_rejects_inventions():
    document = "The service uses certificate-\nrotation every 96 hours."

    assert evidence_match_type(
        document, "The service uses certificate-rotation every 96 hours."
    ) == "exact_normalized"
    assert not evidence_match_type(
        document, "The service uses a quantum security protocol."
    )


def test_stratified_sample_spans_folders_and_size_quartiles_deterministically():
    documents = [
        source(f"docs_{index:020x}", f"group-{index % 3}/file-{index}.pdf", index + 1)
        for index in range(60)
    ]

    first = stratified_sample(documents, 18)
    second = stratified_sample(documents, 18)

    assert [item.source_id for item in first] == [item.source_id for item in second]
    assert len(first) == 18
    assert {Path(item.relative_path).parts[0] for item in first} == {
        "group-0",
        "group-1",
        "group-2",
    }
    assert min(item.size_bytes for item in first) <= 15
    assert max(item.size_bytes for item in first) >= 45
