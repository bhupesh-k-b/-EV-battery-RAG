"""The benchmark: run a held-out question set through every pipeline variant.

Produces one comparison table spanning all three metric layers, so a change
can be read as the tradeoff it actually is. The ablation ladder adds exactly
one mechanism per row — dense-only, +sparse, +rerank, +query expansion, both —
which is what makes a delta attributable to a mechanism rather than to a pile
of simultaneous changes.

Every variant runs through the same :class:`~evrag.pipeline.RAGPipeline` code
path; only the :class:`~evrag.pipeline.PipelineVariant` flags differ.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from ..pipeline import STANDARD_VARIANTS, PipelineVariant, RAGPipeline
from . import retrieval_metrics as rm
from . import ux_metrics as ux
from .generation_metrics import GenerationScores, RagasStyleEvaluator, aggregate_generation


@dataclass
class QuestionRecord:
    """One held-out evaluation question."""

    question_id: str
    question: str
    gold_chunk_ids: list[str]
    reference_answer: str = ""
    source_paper_id: str = ""
    section: str = ""
    provenance: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "QuestionRecord":
        return cls(
            question_id=d["question_id"],
            question=d["question"],
            gold_chunk_ids=list(d.get("gold_chunk_ids", [])),
            reference_answer=d.get("reference_answer", ""),
            source_paper_id=d.get("source_paper_id", ""),
            section=d.get("section", ""),
            provenance=d.get("provenance", ""),
        )


@dataclass
class VariantResult:
    """Aggregated results for one pipeline variant."""

    name: str
    description: str
    n_questions: int
    retrieval: dict[str, float] = field(default_factory=dict)
    generation: dict[str, float] = field(default_factory=dict)
    latency: dict[str, float] = field(default_factory=dict)
    stage_latency: dict[str, dict[str, float]] = field(default_factory=dict)
    ux: dict[str, float] = field(default_factory=dict)
    llm_calls: int = 0
    llm_tokens: dict[str, int] = field(default_factory=dict)
    per_question: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "n_questions": self.n_questions,
            "retrieval": self.retrieval,
            "generation": self.generation,
            "latency": self.latency,
            "stage_latency": self.stage_latency,
            "ux": self.ux,
            "llm_calls": self.llm_calls,
            "llm_tokens": self.llm_tokens,
        }


def load_questions(path: Path, limit: int | None = None) -> list[QuestionRecord]:
    with open(path, "r", encoding="utf-8") as fh:
        records = [QuestionRecord.from_dict(json.loads(line)) for line in fh if line.strip()]
    return records[:limit] if limit else records


def run_variant(
    pipeline: RAGPipeline,
    variant: PipelineVariant,
    questions: Sequence[QuestionRecord],
    generate: bool,
    rate_answers: bool,
    evaluator: RagasStyleEvaluator | None,
    k_values: Sequence[int],
    percentiles: Sequence[float],
    verbose: bool = True,
) -> VariantResult:
    """Run one variant over the whole question set and aggregate."""
    per_question_retrieval: list[dict[str, float]] = []
    generation_scores: list[GenerationScores] = []
    latencies: list[float] = []
    stage_timings: list[dict[str, float]] = []
    ux_ratings: list[dict[str, float]] = []
    details: list[dict] = []
    input_tokens = output_tokens = llm_calls = 0

    for i, record in enumerate(questions, start=1):
        started = time.perf_counter()
        answer, trace = pipeline.answer(record.question, variant, generate=generate)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        retrieved_ids = [c.chunk.chunk_id for c in trace.final]
        metrics = rm.evaluate_retrieval(retrieved_ids, record.gold_chunk_ids, k_values)
        per_question_retrieval.append(metrics)
        latencies.append(elapsed_ms)
        stage_timings.append(dict(trace.timings_ms))

        detail = {
            "question_id": record.question_id,
            "question": record.question,
            "retrieved": retrieved_ids,
            "gold": record.gold_chunk_ids,
            "latency_ms": elapsed_ms,
            **metrics,
        }

        if generate:
            usage = answer.usage or {}
            if "input_tokens" in usage:
                llm_calls += 1
                input_tokens += int(usage.get("input_tokens", 0))
                output_tokens += int(usage.get("output_tokens", 0))
            detail["answer"] = answer.text
            detail["n_citations"] = len(answer.citations)

            if evaluator is not None and evaluator.available:
                scores = evaluator.evaluate(
                    record.question,
                    answer.text,
                    [c.chunk.text for c in trace.final],
                    record.reference_answer,
                )
                generation_scores.append(scores)
                detail.update(scores.to_dict())

            if rate_answers:
                rating = ux.rate_answer(
                    record.question,
                    answer.text,
                    pipeline.cfg.google_api_key,
                    pipeline.cfg.eval["judge_model"],
                )
                ux_ratings.append(rating)
                detail["relevance"] = rating.get("relevance")
                detail["helpfulness"] = rating.get("helpfulness")

        details.append(detail)
        if verbose and (i % 5 == 0 or i == len(questions)):
            running = rm.aggregate(per_question_retrieval)
            print(
                f"    [{i}/{len(questions)}] "
                f"recall@5={running.get('recall@5', 0):.3f} "
                f"mrr={running.get('mrr', 0):.3f} "
                f"({elapsed_ms:.0f} ms/q)",
                flush=True,
            )

    result = VariantResult(
        name=variant.name,
        description=variant.describe(),
        n_questions=len(questions),
        retrieval=rm.aggregate(per_question_retrieval),
        generation=aggregate_generation(generation_scores),
        latency=ux.latency_summary(latencies, percentiles),
        stage_latency=ux.stage_latency_summary(stage_timings, percentiles),
        llm_calls=llm_calls,
        llm_tokens={"input": input_tokens, "output": output_tokens},
        per_question=details,
    )

    if ux_ratings:
        for axis in ("relevance", "helpfulness"):
            values = [r[axis] for r in ux_ratings if isinstance(r.get(axis), (int, float))]
            if values:
                result.ux[axis] = sum(values) / len(values)

    return result


# --- report rendering --------------------------------------------------------

def _fmt(value: float | None, spec: str = ".3f") -> str:
    return "—" if value is None else format(value, spec)


def render_markdown(
    results: list[VariantResult],
    questions: Sequence[QuestionRecord],
    generated: bool,
    k_values: Sequence[int],
) -> str:
    """Render the comparison table across all three metric layers."""
    provenances = sorted({q.provenance for q in questions if q.provenance})
    lines: list[str] = [
        "# Benchmark: hybrid RAG-Fusion ablations",
        "",
        f"- **Questions:** {len(questions)}",
        f"- **Question provenance:** {', '.join(provenances) or 'unknown'}",
        f"- **Generation stage:** {'enabled' if generated else 'skipped (retrieval-only run)'}",
        "",
        "Each row adds exactly one mechanism to the row above it, so a delta is",
        "attributable to that mechanism.",
        "",
    ]

    # An ICT query is a sentence lifted out of its own gold chunk, so it shares
    # surface vocabulary with the target and BM25 can match it almost exactly.
    # Without this note the Layer 1 table reads as "lexical retrieval wins and
    # the rest of the pipeline hurts", which is a property of the question set,
    # not a result about the architecture.
    if "ict" in provenances:
        lines += [
            "> **Read the Layer 1 table with this caveat.** These questions were",
            "> generated by Inverse Cloze Task: each query *is* a sentence taken",
            "> from the chunk it is scored against. Query and target therefore",
            "> share surface vocabulary, which flatters exact-match retrieval and",
            "> compresses the differences this ablation exists to measure. Expect",
            "> `sparse_only` to look unusually strong here. Regenerate with",
            "> `build_eval_set.py --mode llm` for questions phrased the way a user",
            "> would ask them before drawing conclusions about which variant wins.",
            "",
        ]

    lines += [
        "| Variant | Configuration |",
        "|---|---|",
    ]
    for result in results:
        lines.append(f"| `{result.name}` | {result.description} |")

    # --- Layer 1 ---
    ks = list(k_values)
    lines += [
        "",
        "## Layer 1 — Retrieval metrics",
        "",
        "Measured against the gold chunk each question was written from, "
        "independently of generation.",
        "",
        "| Variant | MRR | " + " | ".join(f"Recall@{k}" for k in ks) + " | "
        + " | ".join(f"NDCG@{k}" for k in ks) + " |",
        "|---|" + "---|" * (1 + 2 * len(ks)),
    ]
    for result in results:
        row = [f"`{result.name}`", _fmt(result.retrieval.get("mrr"))]
        row += [_fmt(result.retrieval.get(f"recall@{k}")) for k in ks]
        row += [_fmt(result.retrieval.get(f"ndcg@{k}")) for k in ks]
        lines.append("| " + " | ".join(row) + " |")

    # --- Layer 2 ---
    lines += ["", "## Layer 2 — End-to-end generation metrics (RAGAS definitions)", ""]
    if any(r.generation for r in results):
        lines += [
            "Faithfulness measures grounding in the retrieved context; "
            "context precision/recall measure whether retrieval gave the "
            "generator what it needed.",
            "",
            "`Scored` is how many questions produced a score out of how many "
            "were attempted. Treat any row where those differ as indicative "
            "only: the missing questions are not a random sample.",
            "",
            "| Variant | Scored | Faithfulness | Answer relevancy | Context precision | Context recall |",
            "|---|---|---|---|---|---|",
        ]
        for result in results:
            g = result.generation
            scored = g.get("n_scored")
            attempted = g.get("n_attempted")
            coverage = (
                f"{int(scored)}/{int(attempted)}"
                if scored is not None and attempted is not None
                else "—"
            )
            lines.append(
                f"| `{result.name}` | {coverage} | {_fmt(g.get('faithfulness'))} | "
                f"{_fmt(g.get('answer_relevancy'))} | "
                f"{_fmt(g.get('context_precision'))} | {_fmt(g.get('context_recall'))} |"
            )
    else:
        lines.append(
            "_Not computed — requires `GOOGLE_API_KEY` and a run with "
            "generation enabled._"
        )

    # --- Layer 3 ---
    lines += [
        "",
        "## Layer 3 — User-experience metrics",
        "",
        "| Variant | p50 latency | p95 latency | mean | Relevance (1-5) | Helpfulness (1-5) |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        lat = result.latency
        lines.append(
            f"| `{result.name}` | {_fmt(lat.get('p50_ms'), '.0f')} ms | "
            f"**{_fmt(lat.get('p95_ms'), '.0f')} ms** | "
            f"{_fmt(lat.get('mean_ms'), '.0f')} ms | "
            f"{_fmt(result.ux.get('relevance'), '.2f')} | "
            f"{_fmt(result.ux.get('helpfulness'), '.2f')} |"
        )

    # --- Stage breakdown ---
    lines += [
        "",
        "### Where the latency goes (p95 per stage, ms)",
        "",
        "| Variant | Expansion | Retrieval | Rerank | Fusion | Generation |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        s = result.stage_latency
        lines.append(
            f"| `{result.name}` | "
            + " | ".join(
                _fmt(s.get(stage, {}).get("p95_ms"), ".0f")
                for stage in ("expansion", "retrieval", "rerank", "fusion", "generation")
            )
            + " |"
        )

    # --- Cost ---
    if any(r.llm_calls for r in results):
        lines += [
            "",
            "### LLM usage",
            "",
            "| Variant | Generation calls | Input tokens | Output tokens |",
            "|---|---|---|---|",
        ]
        for result in results:
            lines.append(
                f"| `{result.name}` | {result.llm_calls} | "
                f"{result.llm_tokens.get('input', 0):,} | "
                f"{result.llm_tokens.get('output', 0):,} |"
            )

    lines.append("")
    return "\n".join(lines)


def write_reports(
    results: list[VariantResult],
    questions: Sequence[QuestionRecord],
    output_dir: Path,
    generated: bool,
    k_values: Sequence[int],
) -> None:
    """Write comparison.md, results.json, and results.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)

    markdown = render_markdown(results, questions, generated, k_values)
    (output_dir / "comparison.md").write_text(markdown, encoding="utf-8")

    with open(output_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "n_questions": len(questions),
                "generation_enabled": generated,
                "variants": [r.to_dict() for r in results],
            },
            fh,
            indent=2,
        )

    with open(output_dir / "results_per_question.json", "w", encoding="utf-8") as fh:
        json.dump(
            {r.name: r.per_question for r in results},
            fh,
            indent=2,
        )

    # Flat CSV for spreadsheets / quick plotting.
    columns = ["variant", "description", "n_questions"]
    metric_keys: list[str] = []
    for result in results:
        for source in (result.retrieval, result.generation, result.latency, result.ux):
            for key in source:
                if key not in metric_keys:
                    metric_keys.append(key)
    columns += metric_keys

    rows = [",".join(columns)]
    for result in results:
        merged = {**result.retrieval, **result.generation, **result.latency, **result.ux}
        values = [result.name, f'"{result.description}"', str(result.n_questions)]
        values += [
            "" if merged.get(key) is None else f"{merged.get(key):.6f}"
            for key in metric_keys
        ]
        rows.append(",".join(values))
    (output_dir / "results.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    print(f"\nWrote reports -> {output_dir}")
    print(markdown)


def run_benchmark(
    pipeline: RAGPipeline,
    questions: Sequence[QuestionRecord],
    variants: Sequence[PipelineVariant] | None = None,
    generate: bool = True,
    rate_answers: bool = True,
    output_dir: Path | None = None,
) -> list[VariantResult]:
    """Run every variant and write the reports."""
    variants = list(variants or STANDARD_VARIANTS)
    cfg = pipeline.cfg
    k_values = cfg.eval["k_values"]
    percentiles = cfg.eval["latency_percentiles"]

    evaluator = None
    if generate and cfg.has_llm:
        evaluator = RagasStyleEvaluator(
            api_key=cfg.google_api_key,
            model=cfg.eval["judge_model"],
            dense_encoder=pipeline.dense_encoder,
        )

    # Load the models before the clock starts, so the first question of the
    # first variant does not absorb ~25s of lazy model loading.
    print("Warming up models…", flush=True)
    pipeline.warmup()

    results: list[VariantResult] = []
    for i, variant in enumerate(variants, start=1):
        print(
            f"\n[{i}/{len(variants)}] variant '{variant.name}': {variant.describe()}",
            flush=True,
        )
        results.append(
            run_variant(
                pipeline,
                variant,
                questions,
                generate=generate,
                rate_answers=rate_answers and generate,
                evaluator=evaluator,
                k_values=k_values,
                percentiles=percentiles,
            )
        )

    write_reports(
        results,
        questions,
        output_dir or cfg.results_dir,
        generated=generate,
        k_values=k_values,
    )
    return results
