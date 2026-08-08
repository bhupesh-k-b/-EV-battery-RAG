"""Tests for section-aware chunking."""

from __future__ import annotations

from evrag.ingest.chunk import chunk_blocks
from evrag.ingest.pdf_parse import Block, _looks_like_heading, _normalise
from evrag.types import Paper

PAPER = Paper(
    paper_id="test:001",
    title="Degradation of LFP Cells",
    authors=["A. Author"],
    published="2024-01-01",
    abstract="",
    pdf_path="",
)


def _sentences(n: int, word: str) -> str:
    return " ".join(
        f"This is sentence {i} about {word} and its effect on cell behaviour." for i in range(n)
    )


def test_normalise_rejoins_hyphenated_linebreaks():
    assert "degradation" in _normalise("degrada-\ntion of cells")


def test_normalise_expands_ligatures():
    assert _normalise("eﬃciency") == "efficiency"


def test_heading_detection():
    assert _looks_like_heading("3.1 Cell ageing") == "cell ageing"
    assert _looks_like_heading("Introduction") == "introduction"
    assert _looks_like_heading("IV. RESULTS") == "results"
    assert _looks_like_heading("EXPERIMENTAL SETUP") == "experimental setup"
    assert _looks_like_heading("The cell was cycled at 2C until capacity fell.") is None


def test_chunks_never_span_two_sections():
    blocks = [
        Block(text="Methods", page=1, section="methods", is_heading=True),
        Block(text=_sentences(6, "methods"), page=1, section="methods"),
        Block(text="Results", page=2, section="results", is_heading=True),
        Block(text=_sentences(6, "results"), page=2, section="results"),
    ]
    chunks = chunk_blocks(blocks, PAPER, target_tokens=400, overlap_tokens=40)

    assert chunks, "expected at least one chunk"
    for chunk in chunks:
        body = chunk.text.split("\n\n", 1)[-1]
        # A chunk must not contain sentences from both sections.
        assert not ("about methods" in body and "about results" in body)


def test_chunk_carries_title_and_section_header():
    blocks = [Block(text=_sentences(5, "ageing"), page=3, section="discussion")]
    chunk = chunk_blocks(blocks, PAPER, target_tokens=400)[0]
    assert chunk.text.startswith("Degradation of LFP Cells — discussion")
    assert chunk.section == "discussion"


def test_pages_are_tracked_across_a_chunk():
    blocks = [
        Block(text=_sentences(4, "ageing"), page=2, section="results"),
        Block(text=_sentences(4, "ageing"), page=3, section="results"),
    ]
    chunk = chunk_blocks(blocks, PAPER, target_tokens=1000)[0]
    assert chunk.page_start == 2
    assert chunk.page_end == 3


def test_overlap_reuses_whole_sentences():
    blocks = [Block(text=_sentences(40, "cycling"), page=1, section="results")]
    chunks = chunk_blocks(blocks, PAPER, target_tokens=120, overlap_tokens=40)
    assert len(chunks) > 1

    for chunk in chunks:
        body = chunk.text.split("\n\n", 1)[-1]
        # Every chunk ends on a sentence boundary, so no dangling fragments.
        assert body.rstrip().endswith(".")


def test_chunk_ids_are_stable_and_ordered():
    blocks = [Block(text=_sentences(30, "cycling"), page=1, section="results")]
    first = chunk_blocks(blocks, PAPER, target_tokens=120)
    second = chunk_blocks(blocks, PAPER, target_tokens=120)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert [c.ordinal for c in first] == list(range(len(first)))


def test_short_trailing_text_is_dropped():
    blocks = [Block(text="Too short.", page=1, section="results")]
    assert chunk_blocks(blocks, PAPER, min_chunk_chars=250) == []
