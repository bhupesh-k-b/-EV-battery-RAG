"""Core data types shared across the pipeline.

Kept deliberately small and JSON-serialisable: every stage boundary
(ingest -> index -> retrieve -> rerank -> generate) writes or passes these,
so the pipeline can be resumed or inspected at any point.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Paper:
    """A source document in the corpus."""

    paper_id: str          # e.g. "arxiv:2103.04567v2" or "local:my_paper"
    title: str
    authors: list[str]
    published: str         # ISO date
    abstract: str
    pdf_path: str          # path relative to the repo root
    source_url: str = ""
    categories: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Paper":
        return cls(**d)


@dataclass
class Chunk:
    """A retrievable unit of text.

    ``chunk_id`` is stable across re-runs (``{paper_id}::{ordinal}``) so that
    evaluation ground truth can reference chunks directly.
    """

    chunk_id: str
    paper_id: str
    text: str
    ordinal: int
    page_start: int
    page_end: int
    section: str = ""
    title: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        return cls(**d)

    @property
    def citation_label(self) -> str:
        """Short human-readable provenance string shown in the UI."""
        pages = (
            f"p.{self.page_start}"
            if self.page_start == self.page_end
            else f"pp.{self.page_start}-{self.page_end}"
        )
        head = self.title or self.paper_id
        return f"{head} ({pages})"


@dataclass
class ScoredChunk:
    """A chunk plus the score that put it in a result list.

    ``score`` is whatever the producing stage emits (cosine similarity, BM25,
    RRF score, MaxSim). ``provenance`` records which stage produced it, which
    is what makes the per-stage debug view in the Streamlit app possible.
    """

    chunk: Chunk
    score: float
    provenance: str = ""
    rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "score": self.score,
            "provenance": self.provenance,
            "rank": self.rank,
        }


@dataclass
class Citation:
    """A single grounded span in a generated answer."""

    chunk_id: str
    cited_text: str
    paper_id: str
    title: str
    page_start: int
    page_end: int
    marker: int  # 1-based index shown in the rendered answer, e.g. "[1]"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Answer:
    """Final generated answer with its grounding evidence."""

    question: str
    text: str                       # answer with inline [n] markers
    citations: list[Citation] = field(default_factory=list)
    contexts: list[ScoredChunk] = field(default_factory=list)
    query_variants: list[str] = field(default_factory=list)
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "text": self.text,
            "citations": [c.to_dict() for c in self.citations],
            "contexts": [c.to_dict() for c in self.contexts],
            "query_variants": self.query_variants,
            "stage_timings_ms": self.stage_timings_ms,
            "usage": self.usage,
        }
