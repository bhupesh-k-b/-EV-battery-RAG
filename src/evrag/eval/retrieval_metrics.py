"""Layer 1 — retrieval-component metrics.

These measure whether the right chunks are retrieved *at all*, independently of
what the generator later does with them. Keeping this layer separate matters:
a fluent, well-cited answer built on the wrong three chunks scores well on
faithfulness (it *is* faithful to what it was given) and badly here, and only
this layer can tell you that retrieval is the thing to fix.

All functions take ``retrieved`` as an ordered list of chunk ids (best first)
and ``relevant`` as the set of ground-truth chunk ids.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the relevant chunks that appear in the top ``k``."""
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    hits = len(relevant_set & set(retrieved[:k]))
    return hits / len(relevant_set)


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the top ``k`` results that are relevant."""
    if k <= 0:
        return 0.0
    relevant_set = set(relevant)
    return len(relevant_set & set(retrieved[:k])) / k


def hit_rate_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if any relevant chunk is in the top ``k``, else 0.0."""
    return 1.0 if set(relevant) & set(retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """1 / rank of the first relevant result; 0 if none is retrieved.

    Averaged over a question set this is MRR — the metric that best reflects
    what a reranker buys you, since it only cares where the first good chunk
    landed.
    """
    relevant_set = set(relevant)
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant_set:
            return 1.0 / rank
    return 0.0


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    """Discounted cumulative gain with the standard log2(rank + 1) discount."""
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains[:k], start=1))


def ndcg_at_k(
    retrieved: Sequence[str],
    relevant: Iterable[str],
    k: int,
    graded: dict[str, float] | None = None,
) -> float:
    """Normalised DCG.

    ``graded`` optionally supplies per-chunk relevance grades (e.g. 2.0 for the
    chunk a question was written from, 1.0 for a same-section neighbour). With
    binary relevance every relevant chunk has gain 1.0.
    """
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    grades = graded or {cid: 1.0 for cid in relevant_set}

    actual = [grades.get(cid, 0.0) for cid in retrieved]
    ideal = sorted((grades.get(cid, 0.0) for cid in relevant_set), reverse=True)

    ideal_dcg = dcg_at_k(ideal, k)
    if ideal_dcg == 0.0:
        return 0.0
    return dcg_at_k(actual, k) / ideal_dcg


def evaluate_retrieval(
    retrieved: Sequence[str],
    relevant: Iterable[str],
    k_values: Sequence[int] = (1, 3, 5, 10),
    graded: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute the full metric bundle for one question."""
    relevant_set = set(relevant)
    metrics: dict[str, float] = {
        "mrr": reciprocal_rank(retrieved, relevant_set),
    }
    for k in k_values:
        metrics[f"recall@{k}"] = recall_at_k(retrieved, relevant_set, k)
        metrics[f"precision@{k}"] = precision_at_k(retrieved, relevant_set, k)
        metrics[f"hit_rate@{k}"] = hit_rate_at_k(retrieved, relevant_set, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(retrieved, relevant_set, k, graded)
    return metrics


def aggregate(per_question: list[dict[str, float]]) -> dict[str, float]:
    """Mean of each metric across questions (macro-average)."""
    if not per_question:
        return {}
    keys = per_question[0].keys()
    return {
        key: sum(m.get(key, 0.0) for m in per_question) / len(per_question)
        for key in keys
    }
