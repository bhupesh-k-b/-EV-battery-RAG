"""Build the corpus: fetch arXiv PDFs, extract text, chunk, and persist.

    python scripts/ingest_corpus.py                 # full build from arXiv
    python scripts/ingest_corpus.py --skip-download # re-chunk PDFs already on disk
    python scripts/ingest_corpus.py --local-pdfs DIR  # also ingest your own PDFs

Outputs ``data/processed/papers.jsonl`` and ``data/processed/chunks.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evrag.config import load_config  # noqa: E402
from evrag.ingest.arxiv_fetch import build_corpus  # noqa: E402
from evrag.ingest.chunk import chunk_paper  # noqa: E402
from evrag.types import Paper  # noqa: E402


def _load_local_pdfs(directory: Path) -> list[Paper]:
    """Wrap loose PDFs in a directory as Paper records."""
    papers: list[Paper] = []
    for pdf in sorted(directory.glob("*.pdf")):
        papers.append(
            Paper(
                paper_id=f"local:{pdf.stem}",
                title=pdf.stem.replace("_", " ").replace("-", " "),
                authors=[],
                published="",
                abstract="",
                pdf_path=str(pdf),
                source_url=str(pdf),
            )
        )
    return papers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Re-chunk PDFs already in data/raw instead of querying arXiv.",
    )
    parser.add_argument(
        "--local-pdfs",
        default=None,
        help="Extra directory of PDFs to ingest alongside the arXiv corpus.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. gather papers --------------------------------------------------
    if args.skip_download and cfg.papers_path.exists():
        with open(cfg.papers_path, "r", encoding="utf-8") as fh:
            papers = [Paper.from_dict(json.loads(line)) for line in fh if line.strip()]
        print(f"Reusing {len(papers)} papers from {cfg.papers_path}")
    else:
        papers = build_corpus(
            queries=cfg.corpus["arxiv_queries"],
            max_per_query=cfg.corpus["max_papers_per_query"],
            raw_dir=cfg.raw_dir,
        )

    if args.local_pdfs:
        local = _load_local_pdfs(Path(args.local_pdfs))
        print(f"Adding {len(local)} local PDFs from {args.local_pdfs}")
        papers.extend(local)

    if not papers:
        print("No papers gathered — nothing to do.", file=sys.stderr)
        return 1

    with open(cfg.papers_path, "w", encoding="utf-8") as fh:
        for paper in papers:
            fh.write(json.dumps(paper.to_dict()) + "\n")
    print(f"\nWrote {len(papers)} papers -> {cfg.papers_path}")

    # --- 2. parse + chunk --------------------------------------------------
    ch = cfg.chunking
    all_chunks = []
    for i, paper in enumerate(papers, start=1):
        chunks = chunk_paper(
            paper,
            target_tokens=ch["target_tokens"],
            overlap_tokens=ch["overlap_tokens"],
            min_chunk_chars=ch["min_chunk_chars"],
            chars_per_token=ch["chars_per_token"],
        )
        all_chunks.extend(chunks)
        print(f"[{i}/{len(papers)}] {len(chunks):3d} chunks  {paper.title[:64]}")

    if not all_chunks:
        print("No chunks produced — check PDF extraction.", file=sys.stderr)
        return 1

    with open(cfg.chunks_path, "w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(json.dumps(chunk.to_dict()) + "\n")

    lengths = sorted(len(c.text) for c in all_chunks)
    print(
        f"\nWrote {len(all_chunks)} chunks -> {cfg.chunks_path}\n"
        f"  chars/chunk  min={lengths[0]}  median={lengths[len(lengths) // 2]}  "
        f"max={lengths[-1]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
