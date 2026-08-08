"""Rebuild the Qdrant collection from committed chunks when it is missing.

The repo commits ``data/processed/`` (chunks + BM25 statistics, ~4 MB) and a
prebuilt ``data/index/`` (~16 MB) so a fresh clone — or a Streamlit Cloud
container — can serve the demo immediately. If the index is absent or was built
by an incompatible client version, this rebuilds it from the committed chunks
rather than failing. That costs a few minutes of CPU embedding on first boot
and nothing thereafter.
"""

from __future__ import annotations

import json
from typing import Callable

from ..config import Config
from ..embed.dense import DenseEncoder
from ..embed.sparse import BM25Encoder
from ..types import Chunk
from .store import VectorStore


def ensure_index(
    cfg: Config,
    progress: Callable[[str], None] = print,
) -> VectorStore:
    """Return an open store, rebuilding the collection if it is not usable."""
    store = VectorStore(
        path=cfg.index_path,
        collection=cfg.index["collection"],
        dense_name=cfg.index["dense_vector_name"],
        sparse_name=cfg.index["sparse_vector_name"],
    )

    try:
        if store.exists() and store.count() > 0:
            return store
    except Exception as exc:  # incompatible on-disk format, corrupt segment, …
        progress(f"Existing index unusable ({exc}); rebuilding.")

    if not cfg.chunks_path.exists():
        raise RuntimeError(
            f"No index at {cfg.index_path} and no chunks at {cfg.chunks_path}.\n"
            "Run: python scripts/ingest_corpus.py && python scripts/build_index.py"
        )

    progress("Building the index from committed chunks (first run only)…")
    with open(cfg.chunks_path, "r", encoding="utf-8") as fh:
        chunks = [Chunk.from_dict(json.loads(line)) for line in fh if line.strip()]
    texts = [c.text for c in chunks]

    if cfg.bm25_stats_path.exists():
        bm25 = BM25Encoder.load(cfg.bm25_stats_path)
    else:
        sp = cfg.sparse
        bm25 = BM25Encoder(
            k1=sp["k1"], b=sp["b"], min_df=sp["min_df"], max_vocab=sp["max_vocab"]
        ).fit(texts)
        bm25.save(cfg.bm25_stats_path)
    sparse_vectors = [bm25.encode_document(t) for t in texts]

    emb = cfg.embeddings
    encoder = DenseEncoder(
        model_name=emb["dense_model"],
        query_instruction=emb["query_instruction"],
        batch_size=emb["batch_size"],
        normalize=emb["normalize"],
    )
    progress(f"Embedding {len(texts)} chunks with {emb['dense_model']}…")
    dense_vectors = encoder.encode_passages(texts)

    store.recreate(dense_dim=int(dense_vectors.shape[1]))
    store.upsert(chunks, dense_vectors, sparse_vectors)
    progress(f"Index ready: {store.count()} chunks.")
    return store
