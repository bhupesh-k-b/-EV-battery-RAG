"""Section-aware chunking with sentence-boundary overlap.

Design choices worth defending in a review:

1. **Never merge across a section heading.** A chunk that straddles "Methods"
   and "Results" answers neither question well, and it pollutes the lexical
   signal that BM25 depends on.
2. **Overlap at sentence boundaries, not token boundaries.** Mid-sentence
   overlap produces fragments that read as noise to a cross-encoder and to the
   generator.
3. **Carry the section name and the paper title into the chunk text.** Both the
   dense and the sparse leg then see the context a human would use to judge
   relevance, at a cost of ~15 tokens per chunk.
"""

from __future__ import annotations

import re

from ..types import Chunk, Paper
from .pdf_parse import Block, extract_blocks

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def _split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _est_tokens(text: str, chars_per_token: int) -> int:
    """Cheap local token estimate — good enough for sizing, no tokenizer needed."""
    return max(1, len(text) // max(chars_per_token, 1))


def chunk_blocks(
    blocks: list[Block],
    paper: Paper,
    target_tokens: int = 400,
    overlap_tokens: int = 80,
    min_chunk_chars: int = 250,
    chars_per_token: int = 4,
) -> list[Chunk]:
    """Group extracted blocks into overlapping, section-bounded chunks."""
    chunks: list[Chunk] = []
    ordinal = 0

    # Group blocks by contiguous section so we never merge across a heading.
    groups: list[tuple[str, list[Block]]] = []
    for block in blocks:
        if block.is_heading or not groups or groups[-1][0] != block.section:
            groups.append((block.section, []))
        if not block.is_heading:
            groups[-1][1].append(block)

    for section, section_blocks in groups:
        if not section_blocks:
            continue

        # Flatten the section into (sentence, page) pairs.
        sentences: list[tuple[str, int]] = []
        for block in section_blocks:
            for sentence in _split_sentences(block.text):
                sentences.append((sentence, block.page))

        buf: list[tuple[str, int]] = []
        buf_tokens = 0

        def flush() -> list[tuple[str, int]]:
            """Emit the buffer as a chunk and return the sentences to carry over."""
            nonlocal ordinal, buf_tokens
            if not buf:
                return []
            body = " ".join(s for s, _ in buf)
            if len(body) >= min_chunk_chars:
                pages = [p for _, p in buf]
                header = f"{paper.title} — {section}".strip(" —")
                chunks.append(
                    Chunk(
                        chunk_id=f"{paper.paper_id}::{ordinal}",
                        paper_id=paper.paper_id,
                        text=f"{header}\n\n{body}",
                        ordinal=ordinal,
                        page_start=min(pages),
                        page_end=max(pages),
                        section=section,
                        title=paper.title,
                    )
                )
                ordinal += 1

            # Build the overlap tail from whole sentences, newest first.
            tail: list[tuple[str, int]] = []
            tail_tokens = 0
            for sentence, page in reversed(buf):
                t = _est_tokens(sentence, chars_per_token)
                if tail_tokens + t > overlap_tokens:
                    break
                tail.insert(0, (sentence, page))
                tail_tokens += t
            return tail

        for sentence, page in sentences:
            tokens = _est_tokens(sentence, chars_per_token)
            if buf and buf_tokens + tokens > target_tokens:
                buf = flush()
                buf_tokens = sum(_est_tokens(s, chars_per_token) for s, _ in buf)
            buf.append((sentence, page))
            buf_tokens += tokens

        flush()

    return chunks


def chunk_paper(paper: Paper, **kwargs) -> list[Chunk]:
    """Extract and chunk a single paper. Returns ``[]`` if the PDF is unreadable."""
    try:
        blocks = extract_blocks(paper.pdf_path)
    except Exception as exc:
        print(f"  ! parse failed for {paper.paper_id}: {exc}")
        return []
    if not blocks:
        return []

    # The abstract is the single most retrievable paragraph in a paper; make
    # sure it exists as its own chunk even if extraction mangled the layout.
    chunks = chunk_blocks(blocks, paper, **kwargs)
    if paper.abstract and len(paper.abstract) > 200:
        chunks.insert(
            0,
            Chunk(
                chunk_id=f"{paper.paper_id}::abstract",
                paper_id=paper.paper_id,
                text=f"{paper.title} — abstract\n\n{paper.abstract}",
                ordinal=-1,
                page_start=1,
                page_end=1,
                section="abstract",
                title=paper.title,
            ),
        )
    return chunks
