"""Stage 6 — grounded answer generation with chunk-level citations.

Citations here are **not** self-reported by the model. Each retrieved chunk is
passed as a separate ``document`` content block with ``citations.enabled``, so
the API returns structured citation objects carrying the exact character span
of the source text the model used, plus the index of the document it came from.
That gives a verifiable chunk -> span mapping instead of "[3]" markers the model
could hallucinate, and it is what makes the faithfulness metric meaningful
rather than circular.

Note that citations are incompatible with ``output_config.format`` (the API
returns 400), which is why the answer comes back as prose rather than as a
structured object.
"""

from __future__ import annotations

from ..types import Answer, Citation, ScoredChunk

SYSTEM_PROMPT = """You answer technical questions about electric vehicles and \
lithium-ion battery research, using only the attached source documents.

Rules:
- Ground every factual claim in the attached documents. If they do not contain \
the answer, say so plainly and state what is missing — do not fall back on \
general knowledge.
- Prefer specifics from the sources (numbers, chemistries, test conditions, \
method names) over generic statements.
- When sources disagree, say so and attribute each position.
- Note when a finding is conditional on a specific cell chemistry, temperature, \
C-rate, or test protocol. Battery results rarely transfer across those.
- Structure longer answers with short paragraphs or a brief list. Lead with the \
direct answer, then the supporting detail."""

# Native citations are attached by the API, so asking the model to write its own
# markers would produce a second, unverified numbering alongside the real one.
# In the fallback mode there is no API-side citation, so the opposite is true.
_NATIVE_CITATION_RULE = (
    "\n- Do not write your own bracketed reference markers. Citations are "
    "attached automatically to the spans you draw on."
)
_MANUAL_CITATION_RULE = (
    "\n- Cite sources with bracketed markers matching the source numbers, e.g. "
    "[2]. Every factual sentence needs at least one marker."
)


def _build_documents(contexts: list[ScoredChunk]) -> list[dict]:
    """One ``document`` content block per retrieved chunk, citations enabled."""
    documents = []
    for scored in contexts:
        chunk = scored.chunk
        documents.append(
            {
                "type": "document",
                "source": {
                    "type": "text",
                    "media_type": "text/plain",
                    "data": chunk.text,
                },
                "title": chunk.citation_label,
                # `context` is metadata the model can read but never cites.
                "context": f"chunk_id={chunk.chunk_id}; section={chunk.section}",
                "citations": {"enabled": True},
            }
        )
    return documents


def _render(response, contexts: list[ScoredChunk]) -> tuple[str, list[Citation]]:
    """Turn the API response into markdown with [n] markers plus a citation list.

    The API emits one text block per contiguous cited (or uncited) span, so we
    walk the blocks in order, append the text, and attach a marker whenever a
    block carries citations. Markers are assigned per *chunk*, so repeated
    citations of the same chunk reuse one number.
    """
    parts: list[str] = []
    citations: list[Citation] = []
    marker_by_chunk: dict[str, int] = {}

    for block in response.content:
        if block.type != "text":
            continue
        parts.append(block.text)

        block_citations = getattr(block, "citations", None) or []
        markers_here: list[int] = []
        for citation in block_citations:
            doc_index = getattr(citation, "document_index", None)
            if doc_index is None or not (0 <= doc_index < len(contexts)):
                continue
            chunk = contexts[doc_index].chunk

            marker = marker_by_chunk.get(chunk.chunk_id)
            if marker is None:
                marker = len(marker_by_chunk) + 1
                marker_by_chunk[chunk.chunk_id] = marker
                citations.append(
                    Citation(
                        chunk_id=chunk.chunk_id,
                        cited_text=getattr(citation, "cited_text", ""),
                        paper_id=chunk.paper_id,
                        title=chunk.title,
                        page_start=chunk.page_start,
                        page_end=chunk.page_end,
                        marker=marker,
                    )
                )
            if marker not in markers_here:
                markers_here.append(marker)

        if markers_here:
            parts.append(" " + "".join(f"[{m}]" for m in sorted(markers_here)))

    return "".join(parts).strip(), citations


def generate_extractive(question: str, contexts: list[ScoredChunk]) -> Answer:
    """Offline stand-in: return the top passages verbatim, clearly labelled.

    Used when no ``ANTHROPIC_API_KEY`` is configured. It is not an answer —
    it keeps the demo and the retrieval benchmark usable without credentials.
    """
    lines = [
        "_No `ANTHROPIC_API_KEY` configured, so no answer was generated._",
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
    model: str = "claude-opus-5",
    max_tokens: int = 4000,
    effort: str = "high",
    native_citations: bool = True,
    refusal_fallback: bool = True,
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

    import anthropic

    client = anthropic.Anthropic(api_key=api_key)

    content: list[dict] = []
    if native_citations:
        content.extend(_build_documents(contexts))
    else:
        numbered = "\n\n".join(
            f"[{i}] {c.chunk.citation_label}\n{c.chunk.text}"
            for i, c in enumerate(contexts, start=1)
        )
        content.append({"type": "text", "text": f"<sources>\n{numbered}\n</sources>"})
    content.append({"type": "text", "text": question})

    system = SYSTEM_PROMPT + (
        _NATIVE_CITATION_RULE if native_citations else _MANUAL_CITATION_RULE
    )
    request = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "output_config": {"effort": effort},
        "messages": [{"role": "user", "content": content}],
    }

    # Claude Opus 5 safety classifiers can decline a request (HTTP 200 with
    # stop_reason "refusal"). Server-side fallbacks re-serve it on another
    # model inside the same call. The beta may not be enabled on every
    # account, so a rejection downgrades to the plain endpoint rather than
    # failing the request.
    response = None
    if refusal_fallback:
        try:
            response = client.beta.messages.create(
                **request,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.APIStatusError as exc:
            # Covers accounts without the beta enabled (400) and SDK/API
            # versions that do not know the flag (404). Anything that is not a
            # protocol-level rejection — auth, rate limits, overload — should
            # propagate rather than be silently retried without fallbacks.
            if exc.status_code not in (400, 404):
                raise
            print(f"  ! refusal-fallback beta unavailable ({exc.status_code}); "
                  "using the standard endpoint")
    if response is None:
        response = client.messages.create(**request)

    if response.stop_reason == "refusal":
        category = getattr(getattr(response, "stop_details", None), "category", None)
        return Answer(
            question=question,
            text=(
                "The request was declined by the model's safety classifiers"
                + (f" (category: {category})" if category else "")
                + ". Try rephrasing the question."
            ),
            contexts=contexts,
            usage={"stop_reason": "refusal"},
        )

    text, citations = _render(response, contexts)
    return Answer(
        question=question,
        text=text,
        citations=citations,
        contexts=contexts,
        usage={
            "model": response.model,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "stop_reason": response.stop_reason,
        },
    )
