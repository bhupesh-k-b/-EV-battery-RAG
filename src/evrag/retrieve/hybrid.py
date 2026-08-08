"""Per-query retrieval: dense, sparse, and their RRF-fused hybrid.

This module owns stage 3 of the pipeline — for *one* query variant, run both
retrieval legs and fuse them into a single candidate list. Cross-query fusion
(stage 5) happens later, in :mod:`evrag.pipeline`, over the reranked lists.

Keeping the legs separately callable is what makes the benchmark's
dense-only / sparse-only / hybrid ablations one-liners rather than forks of
the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..embed.dense import DenseEncoder
from ..embed.sparse import BM25Encoder
from ..fuse.rrf import reciprocal_rank_fusion
from ..index.store import VectorStore
from ..types import ScoredChunk


@dataclass
class RetrievalLegs:
    """The raw output of both legs, kept for the UI's per-stage debug view."""

    dense: list[ScoredChunk]
    sparse: list[ScoredChunk]
    hybrid: list[ScoredChunk]


class HybridRetriever:
    """Dense + sparse retrieval over one Qdrant collection."""

    def __init__(
        self,
        store: VectorStore,
        dense_encoder: DenseEncoder,
        bm25_encoder: BM25Encoder,
        dense_top_k: int = 30,
        sparse_top_k: int = 30,
        hybrid_top_k: int = 40,
        rrf_k: int = 60,
    ) -> None:
        self.store = store
        self.dense_encoder = dense_encoder
        self.bm25_encoder = bm25_encoder
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.hybrid_top_k = hybrid_top_k
        self.rrf_k = rrf_k

    def retrieve_dense(self, query: str, top_k: int | None = None) -> list[ScoredChunk]:
        vector = self.dense_encoder.encode_queries([query])[0]
        return self.store.search_dense(vector, top_k or self.dense_top_k)

    def retrieve_sparse(self, query: str, top_k: int | None = None) -> list[ScoredChunk]:
        vector = self.bm25_encoder.encode_query(query)
        return self.store.search_sparse(vector, top_k or self.sparse_top_k)

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int | None = None,
    ) -> RetrievalLegs:
        """Retrieve for one query.

        Args:
            query: The (possibly generated) query variant.
            mode: ``"dense"``, ``"sparse"``, or ``"hybrid"``. The non-hybrid
                modes exist for the benchmark ablations.
            top_k: Override the number of fused candidates returned.
        """
        limit = top_k or self.hybrid_top_k

        if mode == "dense":
            dense = self.retrieve_dense(query)
            return RetrievalLegs(dense=dense, sparse=[], hybrid=dense[:limit])

        if mode == "sparse":
            sparse = self.retrieve_sparse(query)
            return RetrievalLegs(dense=[], sparse=sparse, hybrid=sparse[:limit])

        if mode != "hybrid":
            raise ValueError(f"unknown retrieval mode: {mode!r}")

        dense = self.retrieve_dense(query)
        sparse = self.retrieve_sparse(query)
        hybrid = reciprocal_rank_fusion(
            [dense, sparse], k=self.rrf_k, top_k=limit, provenance="hybrid-rrf"
        )
        return RetrievalLegs(dense=dense, sparse=sparse, hybrid=hybrid)
