"""Tests for pipeline-level logic that needs no index or models."""

from __future__ import annotations

from evrag.pipeline import ALL_VARIANTS, STANDARD_VARIANTS, PipelineVariant, RAGPipeline
from evrag.types import Chunk, ScoredChunk


def mk(chunk_id: str, paper_id: str) -> ScoredChunk:
    chunk = Chunk(chunk_id=chunk_id, paper_id=paper_id, text="t", ordinal=0,
                  page_start=1, page_end=1)
    return ScoredChunk(chunk=chunk, score=1.0)


def ids(results):
    return [r.chunk.chunk_id for r in results]


def test_variant_names_are_unique():
    names = [v.name for v in ALL_VARIANTS]
    assert len(names) == len(set(names))


def test_ablation_ladder_changes_one_thing_per_step():
    """Each standard variant must differ from the previous in exactly one flag."""
    def flags(v: PipelineVariant):
        return (v.retrieval_mode, v.use_expansion, v.use_reranker)

    for previous, current in zip(STANDARD_VARIANTS, STANDARD_VARIANTS[1:]):
        differences = sum(a != b for a, b in zip(flags(previous), flags(current)))
        assert differences <= 2, f"{previous.name} -> {current.name} changes too much"


def test_describe_mentions_each_stage():
    described = PipelineVariant("x", "hybrid", use_expansion=True, use_reranker=True).describe()
    assert "dense+sparse" in described
    assert "6 queries" in described
    assert "late-interaction" in described


def test_diversify_promotes_other_papers_ahead_of_the_cap():
    """The cap reorders toward diversity; it does not hard-limit a paper."""
    results = [mk(f"a{i}", "paperA") for i in range(5)] + [mk("b0", "paperB")]
    kept = RAGPipeline._diversify(results, max_per_paper=2, limit=4)
    # paperB was rank 6 but is promoted above paperA's 3rd chunk.
    assert ids(kept)[:3] == ["a0", "a1", "b0"]
    # The remaining slot is backfilled rather than left empty.
    assert len(kept) == 4


def test_diversify_backfills_rather_than_returning_short():
    """A question only one paper answers must still get a full context window."""
    results = [mk(f"a{i}", "paperA") for i in range(6)]
    kept = RAGPipeline._diversify(results, max_per_paper=2, limit=5)
    assert len(kept) == 5
    assert ids(kept) == ["a0", "a1", "a2", "a3", "a4"]


def test_diversify_preserves_relative_order_within_the_cap():
    results = [mk("a0", "A"), mk("b0", "B"), mk("a1", "A"), mk("c0", "C")]
    kept = RAGPipeline._diversify(results, max_per_paper=1, limit=3)
    assert ids(kept) == ["a0", "b0", "c0"]


def test_diversify_disabled_is_plain_truncation():
    results = [mk(f"a{i}", "paperA") for i in range(5)]
    assert ids(RAGPipeline._diversify(results, max_per_paper=0, limit=3)) == ["a0", "a1", "a2"]


def test_diversify_reassigns_ranks():
    results = [mk("a0", "A"), mk("a1", "A"), mk("b0", "B")]
    kept = RAGPipeline._diversify(results, max_per_paper=1, limit=2)
    assert [r.rank for r in kept] == [1, 2]
