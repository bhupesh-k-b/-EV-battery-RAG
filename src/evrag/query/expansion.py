"""Stage 1 — RAG-Fusion query expansion.

One user question is turned into N+1 query variants (the original plus N
generated). The point is not paraphrase for its own sake: each variant is meant
to *surface a different neighbourhood of chunks*, because a single embedding of
a single phrasing systematically misses passages that use different vocabulary
for the same idea. In a battery corpus that gap is wide — "capacity fade",
"degradation", "ageing", and "SOH decline" are the same concept written four
ways, and BM25 in particular treats them as unrelated.

Two backends:

* **LLM (Claude)** — the real one. Structured outputs guarantee a parseable
  list, so there is no regex-scraping of prose.
* **Deterministic fallback** — rule-based variants (acronym expansion, keyword
  stripping, definitional reframing) used when no API key is configured. It
  exists so the entire retrieval half of the pipeline stays runnable, testable,
  and benchmarkable offline; it is not pretending to match the LLM's quality.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

# Domain glossary used by the offline fallback. Acronym<->expansion mismatches
# are the single biggest lexical recall failure in this corpus.
DOMAIN_SYNONYMS: dict[str, str] = {
    "soc": "state of charge",
    "soh": "state of health",
    "sop": "state of power",
    "rul": "remaining useful life",
    "bms": "battery management system",
    "ev": "electric vehicle",
    "evs": "electric vehicles",
    "lib": "lithium-ion battery",
    "eis": "electrochemical impedance spectroscopy",
    "dod": "depth of discharge",
    "ocv": "open circuit voltage",
    "sei": "solid electrolyte interphase",
    "lfp": "lithium iron phosphate",
    "nmc": "nickel manganese cobalt",
    "v2g": "vehicle to grid",
    "cc-cv": "constant current constant voltage",
    "capacity fade": "degradation ageing capacity loss",
    "degradation": "capacity fade ageing end of life",
    "fast charging": "high rate charging charging protocol",
    "thermal runaway": "thermal propagation safety failure",
}

_QUESTION_WORDS = frozenset(
    "what how why when where which who is are does do did can could "
    "should would will the a an of in on for to and or".split()
)

_QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "variants": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Alternative search queries, one per array entry.",
        }
    },
    "required": ["variants"],
    "additionalProperties": False,
}

_SYSTEM_PROMPT = """You rewrite a user's question into alternative search \
queries for a retrieval system over electric-vehicle and lithium-ion battery \
research papers.

Generate exactly {n} alternative queries. Each one must retrieve a DIFFERENT \
neighbourhood of passages than the others. Use these strategies, roughly one \
per query:

1. Swap the vocabulary: use the technical synonyms a paper would use \
(e.g. "capacity fade" for "battery wearing out", "state of health estimation" \
for "how healthy is the battery").
2. Expand or contract acronyms in the original (SOC, SOH, BMS, RUL, EIS, SEI, \
LFP, NMC, V2G) so both spellings are covered.
3. Ask a narrower sub-question that the answer would need to cite.
4. Ask about the mechanism or the method rather than the outcome.
5. Phrase it as the sentence a paper's abstract would contain, not as a \
question.

Rules:
- Output search queries, not questions to a person. No "please", no "I want".
- Keep every query self-contained; the retriever sees no conversation history.
- Do not restate the original question verbatim.
- Keep each query under 30 words."""


@dataclass
class ExpansionResult:
    """The full set of query variants plus how they were produced."""

    original: str
    variants: list[str] = field(default_factory=list)
    backend: str = "none"
    usage: dict = field(default_factory=dict)

    @property
    def all_queries(self) -> list[str]:
        """Original first, then the generated variants."""
        return [self.original] + self.variants


def _keyword_query(question: str) -> str:
    """Strip question words and punctuation: maximises BM25 signal density."""
    tokens = re.findall(r"[A-Za-z0-9\-]+", question)
    kept = [t for t in tokens if t.lower() not in _QUESTION_WORDS]
    return " ".join(kept) if kept else question


def _synonym_query(question: str) -> str | None:
    """Rewrite acronyms to expansions (and vice versa) using the glossary."""
    lowered = question.lower()
    additions: list[str] = []
    for term, expansion in DOMAIN_SYNONYMS.items():
        if re.search(rf"\b{re.escape(term)}\b", lowered):
            additions.append(expansion)
        elif expansion in lowered and term not in lowered:
            additions.append(term)
    if not additions:
        return None
    return f"{_keyword_query(question)} {' '.join(dict.fromkeys(additions))}"


def expand_offline(question: str, n_variants: int = 5) -> ExpansionResult:
    """Deterministic, dependency-free expansion used when no API key is set."""
    keywords = _keyword_query(question)
    candidates = [
        keywords,
        _synonym_query(question),
        f"{keywords} method approach model",
        f"{keywords} results experimental measurement",
        f"factors affecting {keywords}",
        f"{keywords} in lithium-ion batteries for electric vehicles",
    ]

    seen = {question.strip().lower()}
    variants: list[str] = []
    for candidate in candidates:
        if not candidate:
            continue
        normalised = " ".join(candidate.split())
        key = normalised.lower()
        if key in seen:
            continue
        seen.add(key)
        variants.append(normalised)
        if len(variants) == n_variants:
            break

    return ExpansionResult(original=question, variants=variants, backend="offline")


def expand_with_llm(
    question: str,
    api_key: str,
    model: str = "claude-opus-5",
    n_variants: int = 5,
    max_tokens: int = 2000,
) -> ExpansionResult:
    """Generate query variants with Claude, constrained by a JSON schema."""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=_SYSTEM_PROMPT.format(n=n_variants),
        # Low effort: this is a short rewriting task, not a reasoning one.
        # Structured outputs guarantee the response parses.
        output_config={
            "effort": "low",
            "format": {"type": "json_schema", "schema": _QUERY_SCHEMA},
        },
        messages=[{"role": "user", "content": question}],
    )

    text = next((b.text for b in response.content if b.type == "text"), "{}")
    try:
        variants = json.loads(text).get("variants", [])
    except json.JSONDecodeError:
        variants = []

    cleaned: list[str] = []
    seen = {question.strip().lower()}
    for variant in variants:
        normalised = " ".join(str(variant).split())
        if not normalised or normalised.lower() in seen:
            continue
        seen.add(normalised.lower())
        cleaned.append(normalised)

    return ExpansionResult(
        original=question,
        variants=cleaned[:n_variants],
        backend=f"llm:{model}",
        usage={
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        },
    )


def expand(
    question: str,
    api_key: str | None = None,
    model: str = "claude-opus-5",
    n_variants: int = 5,
    max_tokens: int = 2000,
    enabled: bool = True,
    offline_fallback: bool = True,
) -> ExpansionResult:
    """Expand a question, choosing the backend based on available credentials."""
    if not enabled:
        return ExpansionResult(original=question, variants=[], backend="disabled")

    if api_key:
        try:
            result = expand_with_llm(question, api_key, model, n_variants, max_tokens)
            if result.variants:
                return result
            print("  ! LLM expansion returned no variants; falling back")
        except Exception as exc:
            print(f"  ! LLM expansion failed ({exc}); falling back")

    if offline_fallback:
        return expand_offline(question, n_variants)
    return ExpansionResult(original=question, variants=[], backend="none")
