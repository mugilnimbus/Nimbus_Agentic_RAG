"""Contract tests of the experiment script's markdown table: the MRR interval column and the clear-winner line (Issue #7)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("run_experiment_under_test", ROOT / "scripts" / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(name: str, mrr: float, ci: list[float] | None = None, clear_best: bool | None = None) -> dict:
    row = {"ingestion_name": "I", "retrieval_name": name, "mrr": mrr, "hit_rate": 1.0, "p95_latency_ms": 1200, "mrr_spread": 0.01}
    if ci is not None:
        row["ci"] = {"mrr": ci, "hit_rate": [1.0, 1.0]}
    if clear_best is not None:
        row["clear_best"] = clear_best
    return row


def _cells(table: str, retrieval_name: str) -> dict[str, str]:
    lines = [line for line in table.splitlines() if line.startswith("|")]
    header = [cell.strip() for cell in lines[0].strip("|").split("|")]
    row = next(line for line in lines if f"| {retrieval_name} |" in line)
    return dict(zip(header, (cell.strip() for cell in row.strip("|").split("|"))))


def test_markdown_shows_the_mrr_interval_with_an_en_dash():
    report = {"metrics": ["mrr", "hit_rate"], "with_answers": False, "clear_winner": True,
              "rows": [_row("A", 0.94, [0.912, 0.961], True), _row("B", 0.5, [0.41, 0.6], False)]}
    table = _script().markdown(report)
    assert _cells(table, "A")["MRR 95% CI"] == "0.912–0.961"
    assert _cells(table, "B")["MRR 95% CI"] == "0.410–0.600"


def test_markdown_says_no_clear_winner_under_the_table_when_intervals_overlap():
    report = {"metrics": ["mrr", "hit_rate"], "with_answers": False, "clear_winner": False,
              "rows": [_row("A", 0.6, [0.4, 0.8], False), _row("B", 0.55, [0.35, 0.75], False)]}
    lines = _script().markdown(report).splitlines()
    table_end = max(index for index, line in enumerate(lines) if line.startswith("|"))
    assert any(line.strip() == "No clear winner" for line in lines[table_end + 1:])


def test_markdown_omits_no_clear_winner_when_the_top_row_is_clear_best():
    report = {"metrics": ["mrr", "hit_rate"], "with_answers": False, "clear_winner": True,
              "rows": [_row("A", 1.0, [1.0, 1.0], True), _row("B", 0.0, [0.0, 0.0], False)]}
    assert "No clear winner" not in _script().markdown(report)


def test_markdown_renders_an_old_report_without_ci_as_a_dash():
    # Results from before Issue #7 have no ci, clear_best, or clear_winner: the table still renders
    report = {"metrics": ["mrr", "hit_rate"], "with_answers": False, "rows": [_row("A", 0.9)]}
    table = _script().markdown(report)
    assert _cells(table, "A")["MRR 95% CI"] == "—"


def test_markdown_omits_no_clear_winner_for_a_single_row():
    report = {"metrics": ["mrr", "hit_rate"], "with_answers": False, "clear_winner": False,
              "rows": [_row("A", 0.9, [0.8, 1.0], False)]}
    assert "No clear winner" not in _script().markdown(report)
