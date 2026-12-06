"""Contract tests for nimbus.eval.score: chunk-level metrics and retrieval-only runs."""

import math

import pytest

from testbench.scoring import chunk_gains, ranking_metrics

CASE = {"expected_sources": ["Orchid Relay"], "required_terms": ["7443"]}


def source(name: str, text: str) -> dict:
    return {"asset_name": name, "asset_id": f"asset_{name}", "text": text}


def test_score_gain_two_needs_expected_source_and_required_term():
    # eval.score rule: gain 2 = expected source + required term, 1 = expected source only, 0 = neither
    sources = [source("Orchid Relay", "port 7443"), source("Orchid Relay", "no number"), source("Other", "7443")]
    assert chunk_gains(CASE, sources) == [2, 1, 0]


def test_score_case_without_required_terms_counts_any_expected_source_chunk():
    # eval.score rule: with no required terms, any expected-source chunk has gain 2
    assert chunk_gains({"expected_sources": ["A"]}, [source("A", "x")]) == [2]


def test_score_ranking_metrics_use_the_first_answer_chunk():
    # eval.score: hit rate, MRR, and context precision at k
    metrics = ranking_metrics([0, 2, 1])
    assert (metrics["hit_rate"], metrics["mrr"], metrics["context_precision"], metrics["k"]) == (1.0, 0.5, 0.6667, 3)


def test_score_ndcg_is_one_for_an_ideal_order_and_lower_otherwise():
    # eval.score: nDCG compares the ranking with the same gains sorted
    assert ranking_metrics([2, 1, 0])["ndcg"] == 1.0
    worse = ranking_metrics([0, 1, 2])["ndcg"]
    expected = (1 / math.log2(3) + 3 / math.log2(4)) / (3 + 1 / math.log2(3))
    assert worse == pytest.approx(expected, abs=1e-4)


def test_score_ranking_with_no_answer_chunk_has_no_hit_and_partial_ndcg():
    # eval.score: no gain-2 chunk gives hit rate and MRR of 0; gain-1 chunks keep partial nDCG
    metrics = ranking_metrics([1, 0])
    assert (metrics["hit_rate"], metrics["mrr"]) == (0.0, 0.0)
    assert metrics["ndcg"] == pytest.approx(1 / (3 + 1 / math.log2(3)), abs=1e-4)
    assert ranking_metrics([0, 0])["ndcg"] == 0.0








def test_score_evidence_terms_replace_required_terms_for_chunk_relevance():
    # eval.score rule: evidence terms, when set, decide gain 2 instead of the answer's required terms
    case = {"expected_sources": ["Schema"], "required_terms": ["30 minutes"], "evidence_terms": ["P2", "30"]}
    assert chunk_gains(case, [source("Schema", "('P2', 30)")]) == [2]
    assert chunk_gains({**case, "evidence_terms": []}, [source("Schema", "('P2', 30)")]) == [1]


