"""Ask the pipeline a question from the command line.

    python scripts/ask.py "How does fast charging accelerate capacity fade?"
    python scripts/ask.py "..." --variant dense_only --no-generate
    python scripts/ask.py "..." --trace
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evrag.pipeline import ALL_VARIANTS, PipelineVariant, RAGPipeline  # noqa: E402

_BY_NAME = {v.name: v for v in ALL_VARIANTS}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="The question to answer.")
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--variant",
        default="full",
        choices=sorted(_BY_NAME),
        help="Pipeline ablation to run (default: full).",
    )
    parser.add_argument("--no-generate", action="store_true", help="Retrieval only.")
    parser.add_argument("--trace", action="store_true", help="Show per-stage detail.")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    variant = PipelineVariant(**{**_BY_NAME[args.variant].__dict__})
    if args.top_k:
        variant.final_top_k = args.top_k

    pipeline = RAGPipeline()
    try:
        answer, trace = pipeline.answer(
            args.question, variant, generate=not args.no_generate
        )

        print(f"\n{'=' * 78}\nQuestion: {args.question}")
        print(f"Variant:  {variant.name} — {variant.describe()}")
        print("=" * 78)

        if trace.queries and len(trace.queries) > 1:
            print(f"\nQuery variants ({trace.expansion_backend}):")
            for i, query in enumerate(trace.queries):
                marker = "original" if i == 0 else f"variant {i}"
                print(f"  [{marker:>9}] {query}")

        if args.trace:
            print(f"\nPer-query candidates after hybrid search:")
            for i, candidates in enumerate(trace.per_query_hybrid):
                print(f"  query {i}: {len(candidates)} candidates")

        if answer.text:
            print(f"\n{'-' * 78}\nAnswer\n{'-' * 78}\n{answer.text}\n")

        print(f"{'-' * 78}\nSources\n{'-' * 78}")
        if answer.citations:
            for citation in sorted(answer.citations, key=lambda c: c.marker):
                pages = (
                    f"p.{citation.page_start}"
                    if citation.page_start == citation.page_end
                    else f"pp.{citation.page_start}-{citation.page_end}"
                )
                print(f"[{citation.marker}] {citation.title[:70]} ({pages})")
                if citation.cited_text:
                    snippet = " ".join(citation.cited_text.split())[:160]
                    print(f'    "{snippet}…"')
        else:
            for i, scored in enumerate(trace.final, start=1):
                print(
                    f"[{i}] {scored.chunk.citation_label[:80]}  "
                    f"(score {scored.score:.4f})"
                )

        print(f"\n{'-' * 78}\nTimings (ms)\n{'-' * 78}")
        for stage, value in trace.timings_ms.items():
            print(f"  {stage:<18} {value:8.1f}")
        if answer.usage:
            print(f"\nUsage: {answer.usage}")
        return 0
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())
