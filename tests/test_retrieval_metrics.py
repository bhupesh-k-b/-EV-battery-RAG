"""Tests for the Layer 1 retrieval metrics."""

from __future__ import annotations

import math

import pytest

from evrag.eval.retrieval_metrics import (
    aggregate,
    evaluate_retrieval,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

RETRIEVED = ["c1", "c2", "c3", "c4", "c5"]


def test_recall_counts_relevant_found():
    assert recall_at_k(RETRIEVED, {"c2", "c9"}, k=5) == pytest.approx(0.5)
    assert recall_at_k(RETRIEVED, {"c2"}, k=1) == 0.0
    assert recall_at_k(RETRIEVED, {"c1"}, k=1) == 1.0


def test_precision_divides_by_k_not_by_results():
    # Only 1 of the top 5 is relevant.
    assert precision_at_k(RETRIEVED, {"c3"}, k=5) == pytest.approx(0.2)
    assert precision_at_k(RETRIEVED, {"c1", "c2"}, k=2) == pytest.approx(1.0)


def test_reciprocal_rank_uses_first_hit():
    assert reciprocal_rank(RETRIEVED, {"c3"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RETRIEVED, {"c5", "c2"}) == pytest.approx(1 / 2)
    assert reciprocal_rank(RETRIEVED, {"missing"}) == 0.0


def test_ndcg_is_one_for_perfect_ranking():
    assert ndcg_at_k(RETRIEVED, {"c1", "c2"}, k=5) == pytest.approx(1.0)


def test_ndcg_penalises_lower_placement():
    top = ndcg_at_k(["c1", "x", "y"], {"c1"}, k=3)
    bottom = ndcg_at_k(["x", "y", "c1"], {"c1"}, k=3)
    assert top == pytest.approx(1.0)
    assert bottom == pytest.approx(1 / math.log2(4))
    assert top > bottom


def test_ndcg_supports_graded_relevance():
    graded = {"c1": 1.0, "c2": 3.0}
    # Putting the higher-graded chunk second is not ideal.
    assert ndcg_at_k(["c1", "c2"], graded, k=2, graded=graded) < 1.0
    assert ndcg_at_k(["c2", "c1"], graded, k=2, graded=graded) == pytest.approx(1.0)


def test_empty_relevant_set_is_zero_not_an_error():
    assert recall_at_k(RETRIEVED, set(), k=5) == 0.0
    assert ndcg_at_k(RETRIEVED, set(), k=5) == 0.0
    assert reciprocal_rank(RETRIEVED, set()) == 0.0


def test_evaluate_retrieval_bundle_shape():
    metrics = evaluate_retrieval(RETRIEVED, {"c2"}, k_values=(1, 3))
    assert set(metrics) == {
        "mrr",
        "recall@1", "precision@1", "hit_rate@1", "ndcg@1",
        "recall@3", "precision@3", "hit_rate@3", "ndcg@3",
    }
    assert metrics["hit_rate@1"] == 0.0
    assert metrics["hit_rate@3"] == 1.0


def test_aggregate_is_macro_average():
    per_question = [{"recall@5": 1.0, "mrr": 1.0}, {"recall@5": 0.0, "mrr": 0.0}]
    assert aggregate(per_question) == {"recall@5": 0.5, "mrr": 0.5}
    assert aggregate([]) == {}
