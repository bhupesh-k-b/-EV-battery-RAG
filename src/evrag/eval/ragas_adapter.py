"""Optional bridge to the real `ragas` package, for cross-checking Layer 2.

:mod:`evrag.eval.generation_metrics` implements the four RAGAS metrics directly
so the project does not depend on LangChain and `datasets` at runtime. This
adapter exists so the numbers can be validated against the reference
implementation when someone wants that:

    pip install ragas langchain-google-genai
    python -c "from evrag.eval.ragas_adapter import evaluate_with_ragas"

It is intentionally thin and is not imported anywhere in the main pipeline.
"""

from __future__ import annotations

from typing import Sequence

from ..llm import DEFAULT_MODEL


def evaluate_with_ragas(
    questions: Sequence[str],
    answers: Sequence[str],
    contexts: Sequence[Sequence[str]],
    references: Sequence[str],
    api_key: str,
    model: str = DEFAULT_MODEL,
) -> dict:
    """Run the reference RAGAS metrics over an already-executed set of answers.

    Raises ``ImportError`` with install instructions if `ragas` is absent.
    """
    try:
        from datasets import Dataset
        from langchain_google_genai import ChatGoogleGenerativeAI
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:  # pragma: no cover - optional path
        raise ImportError(
            "The ragas cross-check needs extra packages:\n"
            "    pip install ragas langchain-google-genai datasets"
        ) from exc

    dataset = Dataset.from_dict(
        {
            "question": list(questions),
            "answer": list(answers),
            "contexts": [list(c) for c in contexts],
            "ground_truth": list(references),
        }
    )
    judge = ChatGoogleGenerativeAI(
        model=model, google_api_key=api_key, max_output_tokens=4000
    )
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge,
    )
    return dict(result)
