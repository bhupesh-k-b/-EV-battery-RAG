"""Run the ablation benchmark and write the comparison table.

    # Retrieval metrics only — no API key needed, no cost.
    python scripts/run_benchmark.py --no-generate

    # All three metric layers (needs ANTHROPIC_API_KEY).
    python scripts/run_benchmark.py --limit 25

    # Just two variants, e.g. to check one change quickly.
    python scripts/run_benchmark.py --variants hybrid full
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evrag.config import load_config  # noqa: E402
from evrag.eval.benchmark import load_questions, run_benchmark  # noqa: E402
from evrag.pipeline import ALL_VARIANTS, RAGPipeline  # noqa: E402

_BY_NAME = {v.name: v for v in ALL_VARIANTS}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Cap the question count.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        choices=sorted(_BY_NAME),
        help="Subset of variants to run (default: all six).",
    )
    parser.add_argument(
        "--no-generate",
        action="store_true",
        help="Skip generation: retrieval + latency layers only, zero LLM cost.",
    )
    parser.add_argument(
        "--no-rate",
        action="store_true",
        help="Skip the LLM helpfulness rating pass.",
    )
    parser.add_argument("--output", default=None, help="Output directory.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if not cfg.questions_path.exists():
        print(
            f"No question set at {cfg.questions_path}.\n"
            "Run: python scripts/build_eval_set.py",
            file=sys.stderr,
        )
        return 1

    questions = load_questions(cfg.questions_path, args.limit)
    variants = [_BY_NAME[name] for name in args.variants] if args.variants else None
    generate = not args.no_generate

    if generate and not cfg.has_llm:
        print(
            "No ANTHROPIC_API_KEY found — generation and the RAGAS-style layer "
            "will fall back to offline stand-ins.\n"
            "For a clean retrieval-only benchmark, pass --no-generate.\n"
        )

    print(f"Benchmarking {len(questions)} questions")
    pipeline = RAGPipeline(cfg)
    try:
        run_benchmark(
            pipeline,
            questions,
            variants=variants,
            generate=generate,
            rate_answers=not args.no_rate,
            output_dir=Path(args.output) if args.output else None,
        )
    finally:
        pipeline.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
