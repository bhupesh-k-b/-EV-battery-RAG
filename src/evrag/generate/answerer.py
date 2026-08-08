"""Stage 6 — grounded answer generation with chunk-level citations.

Each retrieved chunk is handed to the model as a numbered source, and the model
is told to mark every factual sentence with the matching ``[n]``. This module
parses those markers back into :class:`Citation` objects, keeping only numbers
that refer to a chunk actually retrieved — a hallucinated ``[47]`` is dropped
rather than rendered.

The bound on what that proves is worth stating plainly: these citations are
**model-reported**. The model decides which marker to write, so it can attach
the wrong number to a sentence or leave one off entirely, and the check here
confirms only that a marker points at a real retrieved chunk, not that the
chunk supports the sentence. That is exactly why the Layer 2 faithfulness
metric judges the answer against the retrieved contexts independently instead
of trusting these markers — otherwise the metric would be circular.
"""

from __future__ import annotations

import re

from ..llm import DEFAULT_MODEL, LLMError, generate_text
from ..types import Answer, Citation, ScoredChunk

SYSTEM_PROMPT = """You answer technical questions about electric vehicles and \
lithium-ion battery research, using only the numbered source passages provided.

Rules:
- Ground every factual claim in the provided sources. If they do not contain \
the answer, say so plainly and state what is missing — do not fall back on \
general knowledge.
- Prefer specifics from the sources (numbers, chemistries, test conditions, \
method names) over generic statements.
- When sources disagree, say so and attribute each position.
- Note when a finding is conditional on a specific cell chemistry, temperature, \
C-rate, or test protocol. Battery results rarely transfer across those.
- Structure longer answers with short paragraphs or a brief list. Lead with the \
direct answer, then the supporting detail."""

_CITATION_RULE = (
    "\n- Cite sources with bracketed markers matching the source numbers, e.g. "
    "[2]. Every factual sentence needs at least one marker. Never cite a number "
    "that is not in the source list."
)

_MARKER = re.compile(r"\[(\d+)\]")


def _format_sources(contexts: list[ScoredChunk]) -> str:
    """Number the chunks so the model has a stable target for each marker."""
    return "\n\n".join(
        f"[{i}] {scored.chunk.citation_label}\n{scored.chunk.text}"
        for i, scored in enumerate(contexts, start=1)
    )


def _parse_citations(text: str, contexts: list[ScoredChunk]) -> list[Citation]:
    """Map ``[n]`` markers in the answer back to the chunks they name.

    Each chunk yields at most one entry however often it is cited, and markers
    outside the range of the retrieved list are ignored so a malformed number
    cannot attribute a claim to the wrong paper. The result is ordered by
    marker, so it reads as a reference list rather than in citation order.
    """
    seen: set[int] = set()
    citations: list[Citation] = []

    for match in _MARKER.finditer(text):
        index = int(match.group(1))
        if index in seen or not (1 <= index <= len(contexts)):
            continue
        seen.add(index)
        chunk = contexts[index - 1].chunk
        citations.append(
            Citation(
                chunk_id=chunk.chunk_id,
                # The model reports which source it used, never which span, so
                # there is no verified quote to attach.
                cited_text="",
                paper_id=chunk.paper_id,
                title=chunk.title,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                marker=index,
            )
        )

    return sorted(citations, key=lambda citation: citation.marker)


def generate_extractive(question: str, contexts: list[ScoredChunk]) -> Answer:
    """Offline stand-in: return the top passages verbatim, clearly labelled.

    Used when no ``GOOGLE_API_KEY`` is configured. It is not an answer — it
    keeps the demo and the retrieval benchmark usable without credentials.
    """
    lines = [
        "_No `GOOGLE_API_KEY` configured, so no answer was generated._",
        "",
        "**Top retrieved passages:**",
        "",
    ]
    citations: list[Citation] = []
    for i, scored in enumerate(contexts[:5], start=1):
        chunk = scored.chunk
        body = chunk.text.split("\n\n", 1)[-1]
        snippet = body[:400].rsplit(" ", 1)[0] + ("…" if len(body) > 400 else "")
        lines.append(f"{i}. {snippet} [{i}]")
        lines.append("")
        citations.append(
            Citation(
                chunk_id=chunk.chunk_id,
                cited_text=snippet,
                paper_id=chunk.paper_id,
                title=chunk.title,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                marker=i,
            )
        )

    return Answer(
        question=question,
        text="\n".join(lines),
        citations=citations,
        contexts=contexts,
        usage={"backend": "extractive-offline"},
    )


def generate(
    question: str,
    contexts: list[ScoredChunk],
    api_key: str | None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 4000,
    temperature: float = 0.7,
) -> Answer:
    """Generate a grounded answer from the final ranked contexts."""
    if not contexts:
        return Answer(
            question=question,
            text="No relevant passages were retrieved for this question.",
            contexts=[],
        )
    if not api_key:
        return generate_extractive(question, contexts)

    prompt = (
        f"<sources>\n{_format_sources(contexts)}\n</sources>\n\n"
        f"Question: {question}"
    )

    try:
        text, usage = generate_text(
            prompt,
            api_key=api_key,
            model=model,
            system=SYSTEM_PROMPT + _CITATION_RULE,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    except Exception as exc:  # noqa: BLE001 - see below
        # Every generation failure becomes a returned Answer rather than a
        # raised exception, including transport-level ones (quota, auth,
        # overload). The benchmark generates thousands of answers in one run;
        # letting a single mid-run 429 unwind the stack discards every result
        # computed up to that point, which is a far worse outcome than a row
        # recording why it is empty. Callers can detect it via usage["error"].
        return Answer(
            question=question,
            text=f"No answer was generated: {exc}",
            contexts=contexts,
            usage={"error": str(exc)},
        )

    return Answer(
        question=question,
        text=text.strip(),
        citations=_parse_citations(text, contexts),
        contexts=contexts,
        usage=usage,
    )
