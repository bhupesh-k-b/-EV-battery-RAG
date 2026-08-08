"""Late-interaction reranking of a hybrid candidate list.

Late interaction *is* the reranker in this pipeline — there is deliberately no
cross-encoder stacked on top of it. A cross-encoder would re-read every
(query, chunk) pair through a full transformer forward pass, roughly doubling
rerank latency; MaxSim over cached token embeddings already captures the
token-level query/document interaction that a bi-encoder's single pooled vector
throws away. Stacking both is latency you can measure and accuracy you mostly
cannot, at this candidate-list size.

One encode per query variant, one encode per candidate chunk, then a matrix
multiply — no second model to host.
"""

from __future__ import annotations

from ..embed.late_interaction import LateInteractionEncoder
from ..types import ScoredChunk


class LateInteractionReranker:
    """Reranks candidates by ColBERT MaxSim against the query."""

    def __init__(self, encoder: LateInteractionEncoder, top_k: int = 15) -> None:
        self.encoder = encoder
        self.top_k = top_k

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        top_k: int | None = None,
    ) -> list[ScoredChunk]:
        """Score candidates by MaxSim and return them best-first."""
        if not candidates:
            return []
        limit = top_k or self.top_k

        scores = self.encoder.score(query, [c.chunk.text for c in candidates])
        return self._to_ranked(candidates, scores, limit)

    def rerank_multi(
        self,
        queries: list[str],
        candidate_lists: list[list[ScoredChunk]],
        top_k: int | None = None,
    ) -> list[list[ScoredChunk]]:
        """Rerank several queries' candidate lists, encoding each chunk once.

        With 6 query variants x ~40 candidates, the naive loop performs ~240
        document forward passes per question. The candidate lists overlap
        heavily by construction — that overlap is the whole point of RAG-Fusion
        — so the union is typically well under half that. Encoding the union
        once and reusing the token embeddings across all six queries turns the
        dominant cost of this stage into a matrix multiply.
        """
        if not queries:
            return []
        limit = top_k or self.top_k

        # Encode the union of candidate chunks exactly once.
        unique_text: dict[str, str] = {}
        for candidates in candidate_lists:
            for candidate in candidates:
                unique_text.setdefault(candidate.chunk.chunk_id, candidate.chunk.text)

        if not unique_text:
            return [[] for _ in queries]

        chunk_ids = list(unique_text)
        doc_vectors = self.encoder.encode_documents([unique_text[c] for c in chunk_ids])
        vectors_by_id = dict(zip(chunk_ids, doc_vectors))

        reranked: list[list[ScoredChunk]] = []
        for query, candidates in zip(queries, candidate_lists):
            if not candidates:
                reranked.append([])
                continue
            query_vectors = self.encoder.encode_query(query)
            scores = [
                self.encoder.maxsim(query_vectors, vectors_by_id[c.chunk.chunk_id])
                for c in candidates
            ]
            reranked.append(self._to_ranked(candidates, scores, limit))
        return reranked

    @staticmethod
    def _to_ranked(
        candidates: list[ScoredChunk], scores: list[float], limit: int
    ) -> list[ScoredChunk]:
        scored = [
            ScoredChunk(
                chunk=candidate.chunk,
                score=float(score),
                provenance="late-interaction",
                rank=0,
            )
            for candidate, score in zip(candidates, scores)
        ]
        scored.sort(key=lambda s: s.score, reverse=True)
        top = scored[:limit]
        for rank, item in enumerate(top, start=1):
            item.rank = rank
        return top
