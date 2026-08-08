"""Tests for citation rendering.

The Anthropic response shape is simple enough to fake, which lets the
chunk -> marker mapping be tested without an API key. This is the logic most
likely to silently mis-attribute a claim to the wrong paper, so it is worth
pinning down.
"""

from __future__ import annotations

from types import SimpleNamespace

from evrag.generate.answerer import _render
from evrag.types import Chunk, ScoredChunk


def ctx(chunk_id: str, paper_id: str, title: str = "A Paper") -> ScoredChunk:
    chunk = Chunk(
        chunk_id=chunk_id, paper_id=paper_id, text="body text", ordinal=0,
        page_start=3, page_end=4, section="results", title=title,
    )
    return ScoredChunk(chunk=chunk, score=1.0)


def text_block(text: str, *citations) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text, citations=list(citations))


def cite(document_index: int, cited_text: str = "evidence") -> SimpleNamespace:
    return SimpleNamespace(
        type="char_location",
        document_index=document_index,
        cited_text=cited_text,
        start_char_index=0,
        end_char_index=len(cited_text),
    )


def response(*blocks) -> SimpleNamespace:
    return SimpleNamespace(content=list(blocks))


CONTEXTS = [ctx("c0", "paperA"), ctx("c1", "paperB"), ctx("c2", "paperC")]


def test_uncited_text_gets_no_marker():
    text, citations = _render(response(text_block("Plain prose.")), CONTEXTS)
    assert text == "Plain prose."
    assert citations == []


def test_marker_is_appended_after_cited_text():
    text, citations = _render(
        response(text_block("Plating accelerates fade.", cite(0))), CONTEXTS
    )
    assert text == "Plating accelerates fade. [1]"
    assert len(citations) == 1
    assert citations[0].chunk_id == "c0"
    assert citations[0].marker == 1


def test_same_chunk_cited_twice_reuses_one_marker():
    text, citations = _render(
        response(
            text_block("First claim.", cite(1)),
            text_block(" Second claim.", cite(1)),
        ),
        CONTEXTS,
    )
    assert text.count("[1]") == 2
    assert len(citations) == 1, "one chunk must not produce two entries"


def test_markers_number_in_order_of_first_appearance():
    _, citations = _render(
        response(
            text_block("From C.", cite(2)),
            text_block(" From A.", cite(0)),
        ),
        CONTEXTS,
    )
    by_chunk = {c.chunk_id: c.marker for c in citations}
    assert by_chunk == {"c2": 1, "c0": 2}


def test_multiple_citations_on_one_block_are_sorted_and_deduped():
    text, _ = _render(
        response(text_block("Both agree.", cite(1), cite(0), cite(1))), CONTEXTS
    )
    assert text.endswith("[1][2]")


def test_out_of_range_document_index_is_ignored():
    """A malformed index must not crash or attribute to the wrong paper."""
    text, citations = _render(
        response(text_block("Claim.", cite(99), cite(-1))), CONTEXTS
    )
    assert text == "Claim."
    assert citations == []


def test_citation_carries_page_and_paper_provenance():
    _, citations = _render(
        response(text_block("Claim.", cite(1, "the cited span"))), CONTEXTS
    )
    citation = citations[0]
    assert citation.paper_id == "paperB"
    assert (citation.page_start, citation.page_end) == (3, 4)
    assert citation.cited_text == "the cited span"


def test_non_text_blocks_are_skipped():
    text, _ = _render(
        response(
            SimpleNamespace(type="thinking", thinking="internal"),
            text_block("Visible."),
        ),
        CONTEXTS,
    )
    assert text == "Visible."
