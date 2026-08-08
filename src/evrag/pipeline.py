"""End-to-end orchestration of the six pipeline stages.

    question
      |
      1. query expansion ......... 1 original + N generated variants
      |
      2/3. per-variant hybrid search
      |      dense (BGE)  ---+
      |                      +--> RRF --> candidates_i
      |      sparse (BM25) --+
      |
      4. per-variant late-interaction rerank (ColBERT MaxSim)
      |
      5. cross-variant RRF ....... one final ranked list
      |
      6. generation .............. grounded answer + citations

Every stage is switchable from :class:`PipelineVariant`, which is what the
benchmark uses to build its comparison table — the ablations run the same code
path as production rather than a parallel implementation of it.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from .config import Config, load_config
from .embed.dense import DenseEncoder
from .embed.late_interaction import LateInteractionEncoder
from .embed.sparse import BM25Encoder
from .fuse.rrf import reciprocal_rank_fusion
from .generate import answerer
from .index.bootstrap import ensure_index
from .index.store import VectorStore
from .query import expansion
from .rerank.late_interaction import LateInteractionReranker
from .retrieve.hybrid import HybridRetriever
from .types import Answer, ScoredChunk


@dataclass
class PipelineVariant:
    """A switchable pipeline configuration, used for ablations."""

    name: str = "full"
    retrieval_mode: str = "hybrid"   # dense | sparse | hybrid
    use_expansion: bool = True
    use_reranker: bool = True
    n_variants: int = 5
    final_top_k: int | None = None
    # None = take the config default; 0 = no cap.
    max_chunks_per_paper: int | None = None

    def describe(self) -> str:
        legs = {"dense": "dense-only", "sparse": "sparse-only", "hybrid": "dense+sparse RRF"}
        bits = [legs[self.retrieval_mode]]
        bits.append(f"{self.n_variants + 1} queries" if self.use_expansion else "1 query")
        bits.append("late-interaction rerank" if self.use_reranker else "no rerank")
        if self.max_chunks_per_paper == 0:
            bits.append("no per-paper cap")
        return ", ".join(bits)


# The ablation ladder reported in benchmarks/comparison.md. Each row adds
# exactly one mechanism, so any accuracy change is attributable.
STANDARD_VARIANTS: list[PipelineVariant] = [
    PipelineVariant("dense_only", "dense", use_expansion=False, use_reranker=False),
    PipelineVariant("sparse_only", "sparse", use_expansion=False, use_reranker=False),
    PipelineVariant("hybrid", "hybrid", use_expansion=False, use_reranker=False),
    PipelineVariant("hybrid_rerank", "hybrid", use_expansion=False, use_reranker=True),
    PipelineVariant("fusion_hybrid", "hybrid", use_expansion=True, use_reranker=False),
    PipelineVariant("full", "hybrid", use_expansion=True, use_reranker=True),
]

# Not part of the ladder — run explicitly with `--variants` to quantify the
# cost of the per-paper diversity cap against the otherwise identical `full`.
EXTRA_VARIANTS: list[PipelineVariant] = [
    PipelineVariant(
        "full_no_diversity", "hybrid", use_expansion=True, use_reranker=True,
        max_chunks_per_paper=0,
    ),
]

ALL_VARIANTS: list[PipelineVariant] = STANDARD_VARIANTS + EXTRA_VARIANTS


@dataclass
class RetrievalTrace:
    """Everything the pipeline did for one question, for debugging and eval."""

    question: str
    queries: list[str] = field(default_factory=list)
    expansion_backend: str = ""
    per_query_hybrid: list[list[ScoredChunk]] = field(default_factory=list)
    per_query_reranked: list[list[ScoredChunk]] = field(default_factory=list)
    final: list[ScoredChunk] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)


class RAGPipeline:
    """Wires the stages together over a prebuilt index."""

    def __init__(self, config: Config | None = None, auto_build: bool = False) -> None:
        self.cfg = config or load_config()

        if auto_build:
            # Used by the deployed app: rebuild from committed chunks if the
            # on-disk collection is missing or unreadable.
            self.store = ensure_index(self.cfg)
        else:
            self.store = VectorStore(
                path=self.cfg.index_path,
                collection=self.cfg.index["collection"],
                dense_name=self.cfg.index["dense_vector_name"],
                sparse_name=self.cfg.index["sparse_vector_name"],
            )
            if not self.store.exists():
                raise RuntimeError(
                    f"No index at {self.cfg.index_path}. "
                    "Run: python scripts/build_index.py"
                )

        emb = self.cfg.embeddings
        self.dense_encoder = DenseEncoder(
            model_name=emb["dense_model"],
            query_instruction=emb["query_instruction"],
            batch_size=emb["batch_size"],
            normalize=emb["normalize"],
        )
        self.bm25_encoder = BM25Encoder.load(self.cfg.bm25_stats_path)

        ret = self.cfg.retrieval
        self.retriever = HybridRetriever(
            store=self.store,
            dense_encoder=self.dense_encoder,
            bm25_encoder=self.bm25_encoder,
            dense_top_k=ret["dense_top_k"],
            sparse_top_k=ret["sparse_top_k"],
            hybrid_top_k=ret["hybrid_top_k"],
            rrf_k=ret["rrf_k"],
        )

        li = emb["late_interaction"]
        self.reranker = LateInteractionReranker(
            encoder=LateInteractionEncoder(
                model_name=li["model"],
                projection_dim=li["projection_dim"],
                query_max_tokens=li["query_max_tokens"],
                doc_max_tokens=li["doc_max_tokens"],
                batch_size=li["batch_size"],
            ),
            top_k=ret["rerank_top_k"],
        )

    # --- helpers -----------------------------------------------------------
    @staticmethod
    @contextmanager
    def _timed(timings: dict[str, float], label: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            timings[label] = (time.perf_counter() - start) * 1000.0

    def warmup(self) -> None:
        """Force lazy model loads so the first measured query is not cold.

        BGE and ColBERT load on first use, which costs ~10s and ~16s
        respectively. Without this, the first question in a benchmark run
        absorbs both and drags the reported mean and p95 well off the steady
        state a user would actually see.
        """
        probe = "battery capacity fade"
        self.dense_encoder.encode_queries([probe])
        self.reranker.encoder.score(probe, [probe])

    @staticmethod
    def _diversify(
        results: list[ScoredChunk], max_per_paper: int, limit: int
    ) -> list[ScoredChunk]:
        """Prefer evidence from several papers, as a **soft** per-paper cap.

        Without this, a question well covered by one paper returns that paper's
        chunks for every slot, and the answer inherits a single publication's
        framing — including its assumptions about chemistry and test protocol.

        The cap is soft on purpose: once every paper has contributed its quota,
        remaining slots are backfilled from the highest-ranked chunks that were
        held back. A question that genuinely only one paper answers should still
        get a full context window rather than a starved one — so this reorders
        the list toward diversity, it does not truncate it.
        """
        if max_per_paper <= 0:
            ordered = list(results[:limit])
        else:
            kept: list[ScoredChunk] = []
            overflow: list[ScoredChunk] = []
            seen: dict[str, int] = {}
            for scored in results:
                paper = scored.chunk.paper_id
                if seen.get(paper, 0) < max_per_paper:
                    seen[paper] = seen.get(paper, 0) + 1
                    kept.append(scored)
                else:
                    overflow.append(scored)
            # Backfill from the demoted chunks if the cap left us short.
            kept.extend(overflow[: max(0, limit - len(kept))])
            ordered = kept[:limit]

        # Return fresh objects: in the single-query path `results` aliases the
        # per-query list held on the trace, and renumbering in place would
        # rewrite the ranks that list is there to record.
        return [
            ScoredChunk(
                chunk=item.chunk,
                score=item.score,
                provenance=item.provenance,
                rank=rank,
            )
            for rank, item in enumerate(ordered, start=1)
        ]

    # --- retrieval (stages 1-5) -------------------------------------------
    def retrieve(
        self,
        question: str,
        variant: PipelineVariant | None = None,
    ) -> RetrievalTrace:
        """Run stages 1-5 and return the final ranked contexts plus a trace."""
        variant = variant or PipelineVariant()
        ret = self.cfg.retrieval
        final_k = variant.final_top_k or ret["final_top_k"]
        trace = RetrievalTrace(question=question)

        # Stage 1 — query expansion.
        with self._timed(trace.timings_ms, "expansion"):
            if variant.use_expansion:
                result = expansion.expand(
                    question,
                    api_key=self.cfg.anthropic_api_key,
                    model=self.cfg.query_expansion["model"],
                    n_variants=variant.n_variants,
                    max_tokens=self.cfg.query_expansion["max_tokens"],
                    enabled=True,
                    offline_fallback=self.cfg.query_expansion["offline_fallback"],
                )
                trace.queries = result.all_queries
                trace.expansion_backend = result.backend
                trace.usage["expansion"] = result.usage
            else:
                trace.queries = [question]
                trace.expansion_backend = "disabled"

        # Stages 2-3 — dense + sparse retrieval per variant, fused with RRF.
        with self._timed(trace.timings_ms, "retrieval"):
            for query in trace.queries:
                legs = self.retriever.retrieve(query, mode=variant.retrieval_mode)
                trace.per_query_hybrid.append(legs.hybrid)

        # Stage 4 — late-interaction rerank per variant.
        with self._timed(trace.timings_ms, "rerank"):
            if variant.use_reranker:
                trace.per_query_reranked = self.reranker.rerank_multi(
                    trace.queries, trace.per_query_hybrid
                )
            else:
                trace.per_query_reranked = trace.per_query_hybrid

        # Stage 5 — cross-variant RRF into one final list, then diversify.
        with self._timed(trace.timings_ms, "fusion"):
            max_per_paper = (
                variant.max_chunks_per_paper
                if variant.max_chunks_per_paper is not None
                else ret.get("max_chunks_per_paper", 0)
            )
            if len(trace.per_query_reranked) == 1:
                fused = trace.per_query_reranked[0]
            else:
                fused = reciprocal_rank_fusion(
                    trace.per_query_reranked,
                    k=ret["rrf_k"],
                    top_k=None,
                    provenance="cross-query-rrf",
                )
            trace.final = self._diversify(fused, max_per_paper, final_k)

        trace.timings_ms["retrieval_total"] = sum(
            trace.timings_ms.get(k, 0.0)
            for k in ("expansion", "retrieval", "rerank", "fusion")
        )
        return trace

    # --- full pipeline (stages 1-6) ---------------------------------------
    def answer(
        self,
        question: str,
        variant: PipelineVariant | None = None,
        generate: bool = True,
    ) -> tuple[Answer, RetrievalTrace]:
        """Run the full pipeline and return the answer plus its trace."""
        trace = self.retrieve(question, variant)

        if not generate:
            result = Answer(
                question=question,
                text="",
                contexts=trace.final,
                query_variants=trace.queries,
                stage_timings_ms=dict(trace.timings_ms),
            )
            return result, trace

        gen_cfg = self.cfg.generation
        with self._timed(trace.timings_ms, "generation"):
            result = answerer.generate(
                question,
                trace.final,
                api_key=self.cfg.anthropic_api_key,
                model=gen_cfg["model"],
                max_tokens=gen_cfg["max_tokens"],
                effort=gen_cfg["effort"],
                native_citations=gen_cfg["native_citations"],
            )

        trace.timings_ms["end_to_end"] = (
            trace.timings_ms["retrieval_total"] + trace.timings_ms["generation"]
        )
        result.query_variants = trace.queries
        result.stage_timings_ms = dict(trace.timings_ms)
        return result, trace

    def close(self) -> None:
        self.store.close()
