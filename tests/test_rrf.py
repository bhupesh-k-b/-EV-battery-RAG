"""Tests for Reciprocal Rank Fusion."""

from __future__ import annotations

import pytest

from evrag.fuse.rrf import reciprocal_rank_fusion
from evrag.types import Chunk, ScoredChunk


def mk(chunk_id: str, score: float = 0.0, provenance: str = "") -> ScoredChunk:
    chunk = Chunk(chunk_id=chunk_id, paper_id="p1", text="t", ordinal=0,
                  page_start=1, page_end=1)
    return ScoredChunk(chunk=chunk, score=score, provenance=provenance)


def ids(results):
    return [r.chunk.chunk_id for r in results]


def test_appearing_in_both_lists_beats_top_of_one():
    """The core RRF property: consensus outranks a single list's #1."""
    dense = [mk("a"), mk("b"), mk("c")]
    sparse = [mk("d"), mk("b"), mk("e")]
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    # "b" is 2nd in both; "a" and "d" are 1st in one and absent from the other.
    assert ids(fused)[0] == "b"


def test_score_matches_formula():
    dense = [mk("a"), mk("b")]
    sparse = [mk("b"), mk("a")]
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    expected = 1 / 61 + 1 / 62  # rank 1 in one list, rank 2 in the other
    for result in fused:
        assert result.score == pytest.approx(expected)


def test_ignores_raw_scores_entirely():
    """RRF must depend on rank only — that is why it needs no calibration."""
    high = [mk("a", 1000.0), mk("b", 999.0)]
    low = [mk("a", 0.001), mk("b", 0.0001)]
    assert ids(reciprocal_rank_fusion([high], k=60)) == ids(
        reciprocal_rank_fusion([low], k=60)
    )


def test_smaller_k_sharpens_top_rank_advantage():
    dense = [mk("a"), mk("b"), mk("c")]
    sparse = [mk("c"), mk("b"), mk("a")]
    sharp = reciprocal_rank_fusion([dense, sparse], k=1)
    smooth = reciprocal_rank_fusion([dense, sparse], k=1000)
    spread_sharp = sharp[0].score - sharp[-1].score
    spread_smooth = smooth[0].score - smooth[-1].score
    assert spread_sharp > spread_smooth


def test_weights_shift_the_ordering():
    dense = [mk("a"), mk("x")]
    sparse = [mk("b"), mk("y")]
    assert ids(reciprocal_rank_fusion([dense, sparse], weights=[1.0, 1.0]))[0] == "a"
    assert ids(reciprocal_rank_fusion([dense, sparse], weights=[0.1, 1.0]))[0] == "b"


def test_top_k_truncates_and_reranks():
    lists = [[mk("a"), mk("b"), mk("c"), mk("d")]]
    fused = reciprocal_rank_fusion(lists, top_k=2)
    assert ids(fused) == ["a", "b"]
    assert [r.rank for r in fused] == [1, 2]


def test_empty_and_mismatched_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[mk("a")]], weights=[1.0, 2.0])


def test_provenance_records_contributing_ranks():
    dense = [mk("a", provenance="dense")]
    sparse = [mk("a", provenance="sparse")]
    fused = reciprocal_rank_fusion([dense, sparse])
    assert "dense@1" in fused[0].provenance
    assert "sparse@1" in fused[0].provenance
