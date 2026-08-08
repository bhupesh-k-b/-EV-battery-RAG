"""Qdrant-backed store holding dense and sparse vectors in one collection.

Running Qdrant in **local (embedded) mode** — ``QdrantClient(path=...)`` — keeps
the whole project to ``pip install`` with no Docker daemon, which matters for
both a clone-and-run README and a Streamlit Community Cloud deployment. The
same code paths work unchanged against a hosted Qdrant by passing a URL.

Both legs live on the same points, as *named vectors*: ``dense`` (cosine over
BGE embeddings) and ``bm25`` (sparse dot product over the BM25 decomposition in
:mod:`evrag.embed.sparse`). One store, one set of payloads, no consistency
problem between a vector index and a separate lexical index.

Note: embedded mode takes an exclusive lock on the index directory, so the
benchmark and the Streamlit app cannot hold it open at the same time.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Iterable

import numpy as np
from qdrant_client import QdrantClient, models

from ..embed.sparse import SparseVector
from ..types import Chunk, ScoredChunk

# Stable namespace so chunk_id -> point id is reproducible across rebuilds.
_UUID_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_UUID_NAMESPACE, chunk_id))


class VectorStore:
    """Thin wrapper over a Qdrant collection with dense + sparse named vectors."""

    def __init__(
        self,
        path: str | Path | None = None,
        url: str | None = None,
        collection: str = "ev_battery_chunks",
        dense_name: str = "dense",
        sparse_name: str = "bm25",
        api_key: str | None = None,
    ) -> None:
        if url:
            self.client = QdrantClient(url=url, api_key=api_key)
        else:
            Path(path).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))
        self.collection = collection
        self.dense_name = dense_name
        self.sparse_name = sparse_name

    # --- lifecycle ---------------------------------------------------------
    def recreate(self, dense_dim: int) -> None:
        """Drop and recreate the collection. Destructive by design (reindexing)."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                self.dense_name: models.VectorParams(
                    size=dense_dim, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                self.sparse_name: models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False)
                )
            },
        )

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def count(self) -> int:
        if not self.exists():
            return 0
        return int(self.client.count(self.collection, exact=True).count)

    def close(self) -> None:
        self.client.close()

    # --- writing -----------------------------------------------------------
    def upsert(
        self,
        chunks: list[Chunk],
        dense_vectors: np.ndarray,
        sparse_vectors: list[SparseVector],
        batch_size: int = 128,
    ) -> None:
        """Write chunks with both vector types attached to the same point."""
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise ValueError(
                f"length mismatch: {len(chunks)} chunks, "
                f"{len(dense_vectors)} dense, {len(sparse_vectors)} sparse"
            )

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            points = []
            for offset, chunk in enumerate(batch):
                i = start + offset
                sparse = sparse_vectors[i]
                points.append(
                    models.PointStruct(
                        id=_point_id(chunk.chunk_id),
                        vector={
                            self.dense_name: dense_vectors[i].tolist(),
                            self.sparse_name: models.SparseVector(
                                indices=sparse.indices, values=sparse.values
                            ),
                        },
                        payload=chunk.to_dict(),
                    )
                )
            self.client.upsert(collection_name=self.collection, points=points)

    # --- reading -----------------------------------------------------------
    def _to_scored(self, points: Iterable, provenance: str) -> list[ScoredChunk]:
        results: list[ScoredChunk] = []
        for rank, point in enumerate(points, start=1):
            payload = point.payload or {}
            results.append(
                ScoredChunk(
                    chunk=Chunk.from_dict(payload),
                    score=float(point.score),
                    provenance=provenance,
                    rank=rank,
                )
            )
        return results

    def search_dense(self, vector: np.ndarray, top_k: int = 30) -> list[ScoredChunk]:
        """Semantic search over the dense named vector."""
        response = self.client.query_points(
            collection_name=self.collection,
            query=np.asarray(vector, dtype=np.float32).tolist(),
            using=self.dense_name,
            limit=top_k,
            with_payload=True,
        )
        return self._to_scored(response.points, "dense")

    def search_sparse(self, vector: SparseVector, top_k: int = 30) -> list[ScoredChunk]:
        """Lexical search: sparse dot product == exact BM25 score."""
        if not vector.indices:
            return []
        response = self.client.query_points(
            collection_name=self.collection,
            query=models.SparseVector(indices=vector.indices, values=vector.values),
            using=self.sparse_name,
            limit=top_k,
            with_payload=True,
        )
        return self._to_scored(response.points, "sparse")

    def get_all_chunks(self) -> list[Chunk]:
        """Scroll the whole collection (used by eval and by the UI's corpus view)."""
        chunks: list[Chunk] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            chunks.extend(Chunk.from_dict(p.payload) for p in points if p.payload)
            if offset is None:
                break
        return chunks
