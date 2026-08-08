"""Embed chunks and load them into Qdrant (dense + sparse named vectors).

    python scripts/build_index.py

Reads ``data/processed/chunks.jsonl``, writes the Qdrant collection under
``data/index/`` and the fitted BM25 statistics to
``data/processed/bm25_stats.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evrag.config import load_config  # noqa: E402
from evrag.embed.dense import DenseEncoder  # noqa: E402
from evrag.embed.sparse import BM25Encoder  # noqa: E402
from evrag.index.store import VectorStore  # noqa: E402
from evrag.types import Chunk  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if not cfg.chunks_path.exists():
        print(
            f"No chunks at {cfg.chunks_path}. Run scripts/ingest_corpus.py first.",
            file=sys.stderr,
        )
        return 1

    with open(cfg.chunks_path, "r", encoding="utf-8") as fh:
        chunks = [Chunk.from_dict(json.loads(line)) for line in fh if line.strip()]
    print(f"Loaded {len(chunks)} chunks")
    texts = [c.text for c in chunks]

    # --- sparse: fit BM25 on the corpus, then encode documents -------------
    t0 = time.perf_counter()
    sp = cfg.sparse
    bm25 = BM25Encoder(
        k1=sp["k1"], b=sp["b"], min_df=sp["min_df"], max_vocab=sp["max_vocab"]
    ).fit(texts)
    sparse_vectors = [bm25.encode_document(t) for t in texts]
    bm25.save(cfg.bm25_stats_path)
    print(
        f"BM25 fitted in {time.perf_counter() - t0:.1f}s: "
        f"{len(bm25.vocab)} terms, avgdl={bm25.avgdl:.1f} "
        f"-> {cfg.bm25_stats_path}"
    )

    # --- dense: embed passages --------------------------------------------
    emb = cfg.embeddings
    encoder = DenseEncoder(
        model_name=emb["dense_model"],
        query_instruction=emb["query_instruction"],
        batch_size=emb["batch_size"],
        normalize=emb["normalize"],
    )
    t0 = time.perf_counter()
    print(f"Embedding with {emb['dense_model']} (first run downloads the model)…")
    dense_vectors = encoder.encode_passages(texts, show_progress=True)
    print(
        f"Embedded {dense_vectors.shape[0]} chunks -> dim {dense_vectors.shape[1]} "
        f"in {time.perf_counter() - t0:.1f}s"
    )

    # --- load into Qdrant --------------------------------------------------
    store = VectorStore(
        path=cfg.index_path,
        collection=cfg.index["collection"],
        dense_name=cfg.index["dense_vector_name"],
        sparse_name=cfg.index["sparse_vector_name"],
    )
    store.recreate(dense_dim=int(dense_vectors.shape[1]))
    store.upsert(chunks, dense_vectors, sparse_vectors)
    total = store.count()
    store.close()

    print(f"\nIndexed {total} points into '{cfg.index['collection']}' at {cfg.index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
