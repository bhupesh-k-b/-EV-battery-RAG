"""Layer 2 — end-to-end generation metrics (RAGAS definitions).

Implements the four standard RAGAS metrics directly against the LLM API rather
than through the `ragas` package. Two reasons, both defensible:

1. **Dependency weight.** `ragas` pulls in LangChain, `datasets`, and its own
   LLM/embedding wrappers. That is a large surface to keep working on Windows
   and inside a 1 GB Streamlit Cloud container for four metrics whose
   definitions fit on one screen.
2. **Transparency.** In an interview, "faithfulness dropped to 0.72" is only a
   useful sentence if you can say exactly how it was computed. Here the judge
   prompts are in this file and the arithmetic is three lines.

An optional adapter for the real library lives in :mod:`evrag.eval.ragas_adapter`
for anyone who wants to cross-check these numbers.

The metrics, as RAGAS defines them:

* **faithfulness** — decompose the answer into atomic claims; the score is the
  fraction of claims entailed by the retrieved contexts. Measures hallucination.
* **answer_relevancy** — generate questions the answer would answer; score is
  their mean embedding similarity to the real question. Measures evasiveness
  and padding, not correctness.
* **context_precision** — of the retrieved contexts, how many are actually
  useful, weighted by rank. Measures whether the reranker put signal on top.
* **context_recall** — decompose the reference answer into sentences; the score
  is the fraction attributable to the retrieved contexts. Measures whether
  retrieval found everything the answer needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..llm import DEFAULT_MODEL, generate_json, schema_rule

# --- judge prompts -----------------------------------------------------------

_CLAIMS_SYSTEM = """Break the answer into atomic factual claims.

An atomic claim states exactly one fact and stands alone without the \
surrounding sentences. Split compound sentences. Drop hedges, restatements of \
the question, and meta-commentary ("the sources do not say", "in summary"). \
If the answer contains no factual claims, return an empty list."""

_CLAIMS_SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {"type": "string"}}},
    "required": ["claims"],
    "additionalProperties": False,
}

_ENTAILMENT_SYSTEM = """For each numbered claim, decide whether the provided \
context passages support it.

Answer 1 if the claim can be directly inferred from the passages, 0 if it \
cannot. Judge only against the passages — a claim that is true in general but \
absent from the passages scores 0. Return one verdict per claim, in order."""

_ENTAILMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "supported": {"type": "integer"},
                    "reason": {"type": "string"},
                },
                "required": ["supported", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}

_REVERSE_Q_SYSTEM = """Given an answer, write the questions it answers.

Write {n} distinct questions that this answer would be a good response to. \
Base them strictly on what the answer says — do not use outside knowledge. If \
the answer is evasive or non-committal, your questions should reflect that \
vagueness rather than inventing specificity."""

_REVERSE_Q_SCHEMA = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["questions"],
    "additionalProperties": False,
}

_CONTEXT_USEFUL_SYSTEM = """For each numbered context passage, decide whether \
it is useful for answering the question, given the reference answer.

Answer 1 if the passage contains information that the reference answer uses or \
that a correct answer would need. Answer 0 if it is on-topic but does not \
contribute. Return one verdict per passage, in order."""

_CONTEXT_RECALL_SYSTEM = """For each numbered sentence from a reference \
answer, decide whether it can be attributed to the provided context passages.

Answer 1 if the sentence's content is present in or directly inferable from \
the passages, 0 otherwise. Return one verdict per sentence, in order."""

_VERDICTS_SCHEMA = _ENTAILMENT_SCHEMA


@dataclass
class GenerationScores:
    """RAGAS-style scores for one question. ``None`` means not computable."""

    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "context_precision": self.context_precision,
            "context_recall": self.context_recall,
        }


class RagasStyleEvaluator:
    """Computes the four metrics using an LLM judge plus a local encoder."""

    def __init__(
        self,
        api_key: str | None,
        model: str = DEFAULT_MODEL,
        dense_encoder=None,
        n_reverse_questions: int = 3,
        # Generous because reasoning models spend most of this on thinking
        # tokens before the first character of JSON. A verdict list truncated
        # at the ceiling fails to parse and takes all four metrics down with
        # it, so headroom here is cheaper than a lost benchmark row.
        max_tokens: int = 16000,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.dense_encoder = dense_encoder
        self.n_reverse_questions = n_reverse_questions
        self.max_tokens = max_tokens

    @property
    def available(self) -> bool:
        return self.api_key is not None

    # --- low-level judge call ---------------------------------------------
    def _judge(self, system: str, user: str, schema: dict) -> dict:
        """One judge call. The schema goes in the prompt, since the JSON
        response type guarantees valid JSON but not a particular shape."""
        payload, _ = generate_json(
            user,
            api_key=self.api_key,
            model=self.model,
            system=system + schema_rule(schema),
            max_tokens=self.max_tokens,
        )
        return payload

    @staticmethod
    def _numbered(items: Sequence[str], label: str) -> str:
        return "\n\n".join(f"[{i}] {item}" for i, item in enumerate(items, start=1)) or f"(no {label})"

    @staticmethod
    def _verdict_mean(payload: dict, expected: int) -> float | None:
        verdicts = payload.get("verdicts", [])[:expected]
        if not verdicts:
            return None
        return sum(1.0 if v.get("supported") else 0.0 for v in verdicts) / len(verdicts)

    # --- individual metrics ------------------------------------------------
    def faithfulness(self, answer: str, contexts: Sequence[str]) -> tuple[float | None, dict]:
        """Fraction of the answer's atomic claims entailed by the contexts."""
        if not answer.strip() or not contexts:
            return None, {}

        claims = self._judge(
            _CLAIMS_SYSTEM, f"<answer>\n{answer}\n</answer>", _CLAIMS_SCHEMA
        ).get("claims", [])
        if not claims:
            # No factual claims to check (e.g. an honest "not covered" answer).
            return None, {"claims": []}

        payload = self._judge(
            _ENTAILMENT_SYSTEM,
            f"<context>\n{self._numbered(contexts, 'context')}\n</context>\n\n"
            f"<claims>\n{self._numbered(claims, 'claims')}\n</claims>",
            _ENTAILMENT_SCHEMA,
        )
        score = self._verdict_mean(payload, len(claims))
        return score, {"claims": claims, "verdicts": payload.get("verdicts", [])}

    def answer_relevancy(self, question: str, answer: str) -> tuple[float | None, dict]:
        """Mean similarity between the real question and questions reverse-generated
        from the answer."""
        if not answer.strip() or self.dense_encoder is None:
            return None, {}

        generated = self._judge(
            _REVERSE_Q_SYSTEM.format(n=self.n_reverse_questions),
            f"<answer>\n{answer}\n</answer>",
            _REVERSE_Q_SCHEMA,
        ).get("questions", [])
        if not generated:
            return None, {}

        vectors = self.dense_encoder.encode_queries([question] + list(generated))
        original, others = vectors[0], vectors[1:]
        # Encoder normalises, so the dot product is cosine similarity.
        similarities = [float(np.dot(original, v)) for v in others]
        return float(np.mean(similarities)), {
            "generated_questions": generated,
            "similarities": similarities,
        }

    def context_precision(
        self, question: str, contexts: Sequence[str], reference: str
    ) -> tuple[float | None, dict]:
        """Rank-weighted average precision over the retrieved contexts."""
        if not contexts or not reference.strip():
            return None, {}

        payload = self._judge(
            _CONTEXT_USEFUL_SYSTEM,
            f"<question>{question}</question>\n\n"
            f"<reference_answer>{reference}</reference_answer>\n\n"
            f"<contexts>\n{self._numbered(contexts, 'contexts')}\n</contexts>",
            _VERDICTS_SCHEMA,
        )
        verdicts = payload.get("verdicts", [])[: len(contexts)]
        if not verdicts:
            return None, {}

        useful = [1.0 if v.get("supported") else 0.0 for v in verdicts]
        if sum(useful) == 0:
            return 0.0, {"useful": useful}

        # Average precision: precision@k averaged over the ranks that hit.
        running, total = 0.0, 0.0
        for i, flag in enumerate(useful, start=1):
            if flag:
                running += 1.0
                total += running / i
        return total / sum(useful), {"useful": useful}

    def context_recall(
        self, contexts: Sequence[str], reference: str
    ) -> tuple[float | None, dict]:
        """Fraction of the reference answer's sentences supported by the contexts."""
        if not contexts or not reference.strip():
            return None, {}

        sentences = [s.strip() for s in reference.replace("\n", " ").split(". ") if len(s.strip()) > 20]
        if not sentences:
            return None, {}

        payload = self._judge(
            _CONTEXT_RECALL_SYSTEM,
            f"<contexts>\n{self._numbered(contexts, 'contexts')}\n</contexts>\n\n"
            f"<sentences>\n{self._numbered(sentences, 'sentences')}\n</sentences>",
            _VERDICTS_SCHEMA,
        )
        score = self._verdict_mean(payload, len(sentences))
        return score, {"sentences": sentences}

    # --- driver ------------------------------------------------------------
    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: Sequence[str],
        reference: str = "",
    ) -> GenerationScores:
        """Compute all four metrics for one question."""
        if not self.available:
            return GenerationScores(detail={"skipped": "no GOOGLE_API_KEY"})

        scores = GenerationScores()
        try:
            scores.faithfulness, faith_detail = self.faithfulness(answer, contexts)
            scores.detail["faithfulness"] = faith_detail

            scores.answer_relevancy, rel_detail = self.answer_relevancy(question, answer)
            scores.detail["answer_relevancy"] = rel_detail

            if reference:
                scores.context_precision, prec_detail = self.context_precision(
                    question, contexts, reference
                )
                scores.detail["context_precision"] = prec_detail

                scores.context_recall, recall_detail = self.context_recall(
                    contexts, reference
                )
                scores.detail["context_recall"] = recall_detail
        except Exception as exc:
            scores.detail["error"] = str(exc)
            print(f"  ! generation metrics failed: {exc}")
        return scores


def aggregate_generation(scores: list[GenerationScores]) -> dict[str, float]:
    """Mean of each metric across questions, ignoring ``None`` values.

    ``n_scored`` and ``n_attempted`` are carried alongside the means because a
    mean says nothing about how many questions survived to produce it. A run
    that loses most of its generations to API failures still yields a
    confident-looking 1.000, and if the losses correlate with something the
    ablation is measuring — a slow variant self-throttles and so completes more
    calls than a fast one — the comparison is confounded rather than merely
    noisy. Reporting the denominator is what makes that visible.
    """
    out: dict[str, float] = {}
    scored = 0
    for key in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        values = [getattr(s, key) for s in scores if getattr(s, key) is not None]
        if values:
            out[key] = sum(values) / len(values)
            scored = max(scored, len(values))
    if out:
        out["n_scored"] = float(scored)
        out["n_attempted"] = float(len(scores))
    return out
