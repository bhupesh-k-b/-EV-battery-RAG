"""Reciprocal Rank Fusion.

RRF combines ranked lists using *ranks only*, never raw scores::

    RRF(d) = sum over lists L of  1 / (k + rank_L(d))

That property is the whole reason it is used twice in this pipeline. Cosine
similarity, BM25, and MaxSim live on completely different and unnormalised
scales — any score-based combination needs a calibration step that has to be
re-tuned whenever a model or corpus changes. RRF needs none, which makes it
both the right tool for fusing dense+sparse within a query and for fusing the
six per-query result lists at the end.

``k`` (default 60, from Cormack et al. 2009) damps the contribution of top
ranks so that a single list cannot dominate the fusion.
"""

from __future__ import annotations

from collections import defaultdict

from ..types import ScoredChunk


def reciprocal_rank_fusion(
    result_lists: list[list[ScoredChunk]],
    k: int = 60,
    top_k: int | None = None,
    weights: list[float] | None = None,
    provenance: str = "rrf",
) -> list[ScoredChunk]:
    """Fuse ranked lists of chunks into one ranked list.

    Args:
        result_lists: One ranked list per retriever (or per query variant).
            Each list is assumed to be ordered best-first.
        k: RRF smoothing constant.
        top_k: Truncate the fused list. ``None`` keeps everything.
        weights: Optional per-list weight; defaults to uniform. Useful for
            asking "what if the lexical leg mattered half as much?" without
            touching the fusion maths.
        provenance: Label written onto the returned chunks.

    Returns:
        Chunks ranked by fused score, best first.
    """
    if weights is None:
        weights = [1.0] * len(result_lists)
    if len(weights) != len(result_lists):
        raise ValueError("weights must have one entry per result list")

    fused_scores: dict[str, float] = defaultdict(float)
    chunk_by_id: dict[str, ScoredChunk] = {}
    contributions: dict[str, list[str]] = defaultdict(list)

    for list_index, (results, weight) in enumerate(zip(result_lists, weights)):
        for rank, scored in enumerate(results, start=1):
            cid = scored.chunk.chunk_id
            fused_scores[cid] += weight / (k + rank)
            contributions[cid].append(f"{scored.provenance or list_index}@{rank}")
            # Keep the first-seen chunk object; payloads are identical.
            chunk_by_id.setdefault(cid, scored)

    ordered = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
    if top_k is not None:
        ordered = ordered[:top_k]

    fused: list[ScoredChunk] = []
    for rank, (cid, score) in enumerate(ordered, start=1):
        source = chunk_by_id[cid]
        fused.append(
            ScoredChunk(
                chunk=source.chunk,
                score=score,
                provenance=f"{provenance}[{'+'.join(contributions[cid])}]",
                rank=rank,
            )
        )
    return fused
