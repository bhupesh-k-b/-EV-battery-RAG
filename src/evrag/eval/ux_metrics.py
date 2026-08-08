"""Layer 3 — user-experience metrics: latency and a helpfulness rating.

Latency is reported as percentiles, not means. A mean hides the tail, and the
tail is what users actually experience — a pipeline that averages 2s but has a
9s p95 feels broken. p95 is also the number that makes the cost of running six
query variants concrete rather than theoretical.
"""

from __future__ import annotations

import json
import re
from statistics import mean
from typing import Sequence

_JUDGE_SYSTEM = """You rate answers produced by a retrieval system over \
electric-vehicle and lithium-ion battery research papers.

Rate the answer on two axes, each 1-5:

relevance — does it address what was actually asked?
  1 = off-topic; 3 = addresses the topic but misses the specific question;
  5 = answers precisely the question asked.

helpfulness — would a graduate engineer be able to act on this?
  1 = vague or evasive; 3 = correct but thin, or missing key conditions;
  5 = specific, includes the numbers/conditions/methods that matter, and is
      honest about what the sources do not establish.

Judge only what is written. Do not reward length or confident tone. An answer \
that correctly says the sources do not cover something is not penalised on \
helpfulness."""

_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "relevance": {"type": "integer"},
        "helpfulness": {"type": "integer"},
        "reason": {"type": "string"},
    },
    "required": ["relevance", "helpfulness", "reason"],
    "additionalProperties": False,
}


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (``p`` in 0-100). Returns 0.0 if empty."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (p / 100.0) * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def latency_summary(
    latencies_ms: Sequence[float],
    percentiles: Sequence[float] = (50, 95),
) -> dict[str, float]:
    """Summarise a set of end-to-end latencies."""
    if not latencies_ms:
        return {}
    summary = {
        "mean_ms": float(mean(latencies_ms)),
        "min_ms": float(min(latencies_ms)),
        "max_ms": float(max(latencies_ms)),
    }
    for p in percentiles:
        summary[f"p{int(p)}_ms"] = percentile(latencies_ms, p)
    return summary


def stage_latency_summary(
    stage_timings: list[dict[str, float]],
    percentiles: Sequence[float] = (50, 95),
) -> dict[str, dict[str, float]]:
    """Per-stage latency breakdown — shows which stage owns the tail."""
    if not stage_timings:
        return {}
    stages = {key for timing in stage_timings for key in timing}
    return {
        stage: latency_summary(
            [t[stage] for t in stage_timings if stage in t], percentiles
        )
        for stage in sorted(stages)
    }


def _heuristic_rating(question: str, answer: str) -> dict[str, float]:
    """Offline stand-in when no judge model is available.

    Deliberately crude and labelled as such: it rewards question-term coverage
    and the presence of citations. It is a smoke signal, not a quality score.
    """
    if not answer.strip():
        return {"relevance": 1.0, "helpfulness": 1.0, "backend": "heuristic"}

    question_terms = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", question)}
    answer_terms = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", answer)}
    coverage = len(question_terms & answer_terms) / max(len(question_terms), 1)
    has_citations = bool(re.search(r"\[\d+\]", answer))

    relevance = 1.0 + 4.0 * min(coverage, 1.0)
    helpfulness = min(5.0, relevance * (1.0 if has_citations else 0.7))
    return {
        "relevance": round(relevance, 2),
        "helpfulness": round(helpfulness, 2),
        "backend": "heuristic",
    }


def rate_answer(
    question: str,
    answer: str,
    api_key: str | None,
    model: str = "claude-opus-5",
) -> dict[str, float]:
    """Score one answer for relevance and helpfulness on a 1-5 rubric."""
    if not api_key:
        return _heuristic_rating(question, answer)
    if not answer.strip():
        return {"relevance": 1.0, "helpfulness": 1.0, "backend": "empty-answer"}

    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    try:
        response = client.messages.create(
            model=model,
            max_tokens=1500,
            system=_JUDGE_SYSTEM,
            output_config={
                "effort": "low",
                "format": {"type": "json_schema", "schema": _JUDGE_SCHEMA},
            },
            messages=[
                {
                    "role": "user",
                    "content": f"<question>{question}</question>\n\n<answer>{answer}</answer>",
                }
            ],
        )
        text = next((b.text for b in response.content if b.type == "text"), "{}")
        parsed = json.loads(text)
        return {
            "relevance": float(parsed["relevance"]),
            "helpfulness": float(parsed["helpfulness"]),
            "reason": parsed.get("reason", ""),
            "backend": f"llm:{model}",
        }
    except Exception as exc:
        print(f"  ! judge failed ({exc}); using heuristic rating")
        return _heuristic_rating(question, answer)
