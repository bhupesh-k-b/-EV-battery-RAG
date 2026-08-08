"""PDF text extraction with page tracking and light academic-layout cleanup.

Research PDFs are messy: two-column layouts, running headers, hyphenated line
breaks, reference sections that dominate the token count without ever being a
useful answer. Extraction here is deliberately opinionated about all four,
because chunk quality caps retrieval quality no matter how good the retriever.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz

# A heading looks like "3 Methods", "3.1. Cell ageing", "IV. RESULTS", "Abstract".
_NUMBERED_HEADING = re.compile(
    r"^\s*((?:\d+(?:\.\d+)*\.?)|(?:[IVXLC]+\.))\s+([A-Z][^.!?]{2,80})\s*$"
)
_NAMED_HEADING = re.compile(
    r"^\s*(abstract|introduction|background|related work|methodology|methods?|"
    r"experimental(?: setup)?|results?(?: and discussion)?|discussion|"
    r"conclusions?(?: and future work)?|acknowledg(?:e)?ments?|references|"
    r"appendix)\s*:?\s*$",
    re.IGNORECASE,
)
# Everything from here on is bibliography, not answerable content.
_STOP_SECTIONS = {"references", "bibliography", "acknowledgments", "acknowledgements"}

_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}


@dataclass
class Block:
    """A paragraph-sized piece of text with its page number and section."""

    text: str
    page: int
    section: str
    is_heading: bool = False


def _normalise(text: str) -> str:
    for lig, repl in _LIGATURES.items():
        text = text.replace(lig, repl)
    # Join words broken across a line by a hyphen: "degrada-\ntion" -> "degradation"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse single newlines inside a paragraph, keep blank lines as breaks.
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _looks_like_heading(line: str) -> str | None:
    """Return a canonical section name if ``line`` is a heading, else ``None``."""
    stripped = line.strip()
    if not (3 <= len(stripped) <= 90):
        return None
    if named := _NAMED_HEADING.match(stripped):
        return named.group(1).strip().lower()
    if numbered := _NUMBERED_HEADING.match(stripped):
        return numbered.group(2).strip().lower()
    # Short ALL-CAPS lines are headings in many IEEE-style templates.
    if stripped.isupper() and 3 <= len(stripped.split()) <= 8:
        return stripped.lower()
    return None


def _is_boilerplate(text: str) -> bool:
    """Drop running headers, page numbers, and other layout noise."""
    stripped = text.strip()
    if len(stripped) < 25:
        return True
    if re.fullmatch(r"[\d\s.,\-/|]+", stripped):
        return True
    # arXiv stamps a vertical banner down the left margin of page 1.
    if "arXiv:" in stripped and len(stripped) < 120:
        return True
    # Mostly-numeric lines are almost always table rows without their header.
    digits = sum(c.isdigit() for c in stripped)
    if digits / max(len(stripped), 1) > 0.4:
        return True
    return False


def extract_blocks(pdf_path: str | Path, drop_references: bool = True) -> list[Block]:
    """Extract ordered, section-tagged paragraph blocks from a PDF.

    PyMuPDF's ``sort=True`` reading order handles two-column layouts correctly,
    which is why we take blocks rather than raw ``page.get_text()``.
    """
    blocks: list[Block] = []
    section = "front matter"

    with fitz.open(str(pdf_path)) as doc:
        for page_index, page in enumerate(doc, start=1):
            try:
                raw_blocks = page.get_text("blocks", sort=True)
            except Exception:
                continue
            for raw in raw_blocks:
                # (x0, y0, x1, y1, text, block_no, block_type); type 1 = image
                if len(raw) < 5:
                    continue
                if len(raw) > 6 and raw[6] != 0:
                    continue
                text = _normalise(str(raw[4]))
                if not text:
                    continue

                # A block may open with a heading line followed by body text.
                head = _looks_like_heading(text.split("\n")[0]) or _looks_like_heading(text)
                if head is not None:
                    if drop_references and head in _STOP_SECTIONS:
                        return blocks  # everything after this is bibliography
                    section = head
                    blocks.append(Block(text=text, page=page_index, section=section,
                                        is_heading=True))
                    continue

                if _is_boilerplate(text):
                    continue
                blocks.append(Block(text=text, page=page_index, section=section))

    return blocks


def extract_text(pdf_path: str | Path) -> str:
    """Convenience helper: whole-document plain text (used by tests)."""
    return "\n\n".join(b.text for b in extract_blocks(pdf_path))
