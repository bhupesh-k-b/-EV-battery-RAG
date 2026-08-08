"""Tests for citation parsing.

Markers are written by the model, so the parser is the only thing standing
between a malformed number and a claim attributed to the wrong paper. That
makes it worth pinning down, and it needs no API key to test.
"""

from __future__ import annotations

from evrag.generate.answerer import _format_sources, _parse_citations
from evrag.types import Chunk, ScoredChunk


def ctx(chunk_id: str, paper_id: str, title: str = "A Paper") -> ScoredChunk:
    chunk = Chunk(
        chunk_id=chunk_id, paper_id=paper_id, text="body text", ordinal=0,
        page_start=3, page_end=4, section="results", title=title,
    )
    return ScoredChunk(chunk=chunk, score=1.0)


CONTEXTS = [ctx("c0", "paperA"), ctx("c1", "paperB"), ctx("c2", "paperC")]


def test_uncited_prose_yields_no_citations():
    assert _parse_citations("Plain prose with no markers.", CONTEXTS) == []


def test_marker_maps_to_the_matching_source():
    citations = _parse_citations("Plating accelerates fade. [1]", CONTEXTS)
    assert len(citations) == 1
    assert citations[0].chunk_id == "c0"
    assert citations[0].marker == 1


def test_same_source_cited_twice_yields_one_entry():
    citations = _parse_citations("First claim. [2] Second claim. [2]", CONTEXTS)
    assert len(citations) == 1, "one chunk must not produce two entries"
    assert citations[0].chunk_id == "c1"


def test_citations_are_ordered_by_marker_not_by_appearance():
    """The list reads as a reference list, so [1] comes before [3]."""
    citations = _parse_citations("From C. [3] From A. [1]", CONTEXTS)
    assert [c.marker for c in citations] == [1, 3]
    assert [c.chunk_id for c in citations] == ["c0", "c2"]


def test_out_of_range_markers_are_dropped():
    """A hallucinated number must not attribute a claim to the wrong paper."""
    assert _parse_citations("Claim. [99]", CONTEXTS) == []
    assert _parse_citations("Claim. [0]", CONTEXTS) == []


def test_valid_markers_survive_alongside_invalid_ones():
    citations = _parse_citations("A. [2] B. [47]", CONTEXTS)
    assert [c.chunk_id for c in citations] == ["c1"]


def test_citation_carries_page_and_paper_provenance():
    citation = _parse_citations("Claim. [2]", CONTEXTS)[0]
    assert citation.paper_id == "paperB"
    assert (citation.page_start, citation.page_end) == (3, 4)


def test_cited_text_is_empty_because_spans_are_not_reported():
    """The model names a source, never a span — so no quote is invented."""
    assert _parse_citations("Claim. [1]", CONTEXTS)[0].cited_text == ""


def test_sources_are_numbered_from_one():
    """Marker [n] must line up with the nth context, or every citation shifts."""
    rendered = _format_sources(CONTEXTS)
    assert rendered.startswith("[1] ")
    assert "[2] " in rendered and "[3] " in rendered
    assert "[0] " not in rendered
