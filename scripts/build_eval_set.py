"""Build the held-out question set used by the benchmark.

Two generation modes:

**llm** (default when ``ANTHROPIC_API_KEY`` is set) — Claude reads a sampled
chunk and writes a natural question that the chunk answers, plus a reference
answer grounded in it. This is what you want: the questions look like the ones
a real user asks, with vocabulary that differs from the source text.

**ict** (Inverse Cloze Task, Lee et al. 2019) — a sentence is removed from the
chunk and used as the query; the chunk it came from is the gold target. No API
key needed, fully deterministic, and a real retrieval benchmark — but an
*easier* one, because the query shares surface vocabulary with its target.
That biases it toward lexical retrieval, so BM25-only numbers on an ICT set
read higher than they would on natural questions. The benchmark records which
mode produced the set so the table is never read without that caveat.

    python scripts/build_eval_set.py --n 60
    python scripts/build_eval_set.py --n 60 --mode ict
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evrag.config import load_config  # noqa: E402
from evrag.types import Chunk  # noqa: E402

_QUESTION_SYSTEM = """You write evaluation questions for a retrieval system \
over electric-vehicle and lithium-ion battery research papers.

You are given one passage. Write a question that this passage answers, and a \
reference answer drawn only from the passage.

Requirements for the question:
- It must be answerable from this passage alone.
- It must be specific enough that a different passage on the same broad topic \
would NOT answer it — anchor it to the particular method, quantity, chemistry, \
or condition the passage discusses.
- Do NOT copy the passage's distinctive phrasing. Ask it the way an engineer \
who had not read this paper would ask it. This is the whole point: a question \
that reuses the passage's wording tests string matching, not retrieval.
- Do not refer to "the passage", "the paper", "the authors", or "this study".
- One sentence, under 30 words.

The reference answer should be 1-3 sentences, stating only what the passage \
supports."""

_QUESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "reference_answer": {"type": "string"},
        "answerable": {"type": "boolean"},
    },
    "required": ["question", "reference_answer", "answerable"],
    "additionalProperties": False,
}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")

# Front matter and back matter rarely carry answerable technical content.
_SKIP_SECTIONS = {"front matter", "references", "acknowledgments", "acknowledgements"}


def _body(chunk: Chunk) -> str:
    """Chunk text without the injected 'title — section' header line."""
    return chunk.text.split("\n\n", 1)[-1]


def sample_chunks(chunks: list[Chunk], n: int, seed: int = 13) -> list[Chunk]:
    """Sample content-bearing chunks, at most a few per paper for diversity."""
    rng = random.Random(seed)
    eligible = [
        c
        for c in chunks
        if c.section not in _SKIP_SECTIONS and len(_body(c)) > 600
    ]
    rng.shuffle(eligible)

    per_paper: dict[str, int] = {}
    selected: list[Chunk] = []
    cap = max(1, n // 12)
    for chunk in eligible:
        if per_paper.get(chunk.paper_id, 0) >= cap:
            continue
        per_paper[chunk.paper_id] = per_paper.get(chunk.paper_id, 0) + 1
        selected.append(chunk)
        if len(selected) >= n:
            break
    return selected


def _usable_as_query(sentence: str) -> bool:
    """Reject sentences that make degenerate queries.

    Notation-dense sentences ("Lht is the maximum load ... jt quantifies …")
    and citation-marker soup carry almost no retrievable content. They add
    noise to every variant equally, so they do not bias the comparison — but
    they do waste eval budget on questions nothing could reasonably answer.
    """
    if not (60 <= len(sentence) <= 300):
        return False
    words = sentence.split()
    if len(words) < 10:
        return False
    # Mostly-symbolic content: subscripted variables, equations, bare numbers.
    alpha = sum(c.isalpha() or c.isspace() for c in sentence)
    if alpha / len(sentence) < 0.80:
        return False
    # A sentence opening on a short symbol ("Lht is…", "jt quantifies…").
    if len(words[0]) <= 3 and not words[0][0].isupper():
        return False
    # Reference-marker soup, e.g. "as shown in [12], [13], [14]".
    if len(re.findall(r"\[\d+\]", sentence)) > 2:
        return False
    return True


def make_ict_question(chunk: Chunk, rng: random.Random) -> dict | None:
    """Inverse Cloze Task: pull one sentence out to serve as the query."""
    all_sentences = [s.strip() for s in _SENTENCE_SPLIT.split(_body(chunk)) if s.strip()]
    sentences = [s for s in all_sentences if _usable_as_query(s)]
    if len(sentences) < 3:
        return None

    query = rng.choice(sentences)
    # The reference answer is the rest of the chunk, including sentences that
    # were unusable as queries — they are still valid supporting evidence.
    remainder = " ".join(s for s in all_sentences if s != query)
    return {
        "question": query,
        "reference_answer": remainder[:1200],
        "gold_chunk_ids": [chunk.chunk_id],
        "source_paper_id": chunk.paper_id,
        "section": chunk.section,
        "provenance": "ict",
    }


def make_llm_question(chunk: Chunk, client, model: str) -> dict | None:
    """Ask Claude for a natural question answerable by this chunk."""
    response = client.messages.create(
        model=model,
        max_tokens=1500,
        system=_QUESTION_SYSTEM,
        output_config={
            "effort": "low",
            "format": {"type": "json_schema", "schema": _QUESTION_SCHEMA},
        },
        messages=[{"role": "user", "content": f"<passage>\n{chunk.text}\n</passage>"}],
    )
    text = next((b.text for b in response.content if b.type == "text"), "{}")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None

    if not parsed.get("answerable") or not parsed.get("question"):
        return None
    return {
        "question": parsed["question"].strip(),
        "reference_answer": parsed.get("reference_answer", "").strip(),
        "gold_chunk_ids": [chunk.chunk_id],
        "source_paper_id": chunk.paper_id,
        "section": chunk.section,
        "provenance": f"llm:{model}",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--n", type=int, default=60, help="Number of questions.")
    parser.add_argument(
        "--mode",
        choices=["auto", "llm", "ict"],
        default="auto",
        help="auto = llm when an API key is present, else ict.",
    )
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if not cfg.chunks_path.exists():
        print(f"No chunks at {cfg.chunks_path}. Run ingest first.", file=sys.stderr)
        return 1

    with open(cfg.chunks_path, "r", encoding="utf-8") as fh:
        chunks = [Chunk.from_dict(json.loads(line)) for line in fh if line.strip()]

    mode = args.mode
    if mode == "auto":
        mode = "llm" if cfg.has_llm else "ict"
    if mode == "llm" and not cfg.has_llm:
        print("--mode llm requires ANTHROPIC_API_KEY.", file=sys.stderr)
        return 1

    sampled = sample_chunks(chunks, args.n, seed=args.seed)
    print(f"Sampled {len(sampled)} chunks from {len({c.paper_id for c in sampled})} papers")
    print(f"Generating questions in '{mode}' mode…")

    rng = random.Random(args.seed)
    client = None
    if mode == "llm":
        import anthropic

        client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)

    questions: list[dict] = []
    for i, chunk in enumerate(sampled, start=1):
        try:
            record = (
                make_ict_question(chunk, rng)
                if mode == "ict"
                else make_llm_question(chunk, client, cfg.eval["judge_model"])
            )
        except Exception as exc:
            print(f"  ! [{i}] failed: {exc}")
            continue
        if record is None:
            continue
        record["question_id"] = f"q{len(questions):03d}"
        questions.append(record)
        if i % 10 == 0 or mode == "llm":
            print(f"  [{i}/{len(sampled)}] {record['question'][:78]}")

    if not questions:
        print("No questions generated.", file=sys.stderr)
        return 1

    cfg.questions_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.questions_path, "w", encoding="utf-8") as fh:
        for record in questions:
            fh.write(json.dumps(record) + "\n")

    print(f"\nWrote {len(questions)} questions -> {cfg.questions_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
