# Latency and cost: 6 query variants × 3 embedding types vs. single-query hybrid

The headline architecture runs **6 query variants** through **3 embedding
types** (dense, sparse, late-interaction). This note works out what that
actually costs against the simpler alternative — one query, dense + sparse, no
reranking — and where the extra spend is and is not justified.

Measured numbers come from `benchmarks/comparison.md` (56 held-out questions,
2 033 chunks, CPU-only: no GPU anywhere in this project).

---

## 1. What the fan-out multiplies, and what it doesn't

The naive reading is "6 variants × 3 embedding types = 18× the work". That is
wrong on both factors, and the reasons matter more than the number.

**The three embedding types are not three passes over the same data.** They
occupy different points in the pipeline and operate on different amounts of it:

| Embedding | Runs on | Cost per query variant |
|---|---|---|
| Sparse (BM25) | Query string only | Tokenise + IDF lookup — microseconds. The document side was precomputed at index time. |
| Dense (BGE) | Query string only | One forward pass over ~20 tokens. Document vectors were precomputed at index time. |
| Late interaction | Query **and every candidate chunk** | One forward pass over ~20 tokens, plus a forward pass over each candidate at up to 300 tokens. |

Only the third one scales with corpus contact, and it is the entire cost story
for this stage. Dense and sparse retrieval are index lookups; late interaction
is inference.

**The 6 variants do not multiply reranking by 6.** Their candidate lists
overlap heavily — that overlap is precisely what RAG-Fusion is engineered to
produce — so the pipeline encodes the *union* once and reuses those token
embeddings across all six queries (`LateInteractionReranker.rerank_multi`).
In practice the union of 6 × 40 candidate slots is far below 240 unique chunks,
so the reranker cost grows sub-linearly in the number of variants. Without that
sharing, reranking would dominate everything else in the pipeline.

What genuinely does multiply by 6:

- 6 dense query encodes (small)
- 6 sparse query encodes (negligible)
- 6 Qdrant dense searches + 6 sparse searches
- 6 per-query RRF fusions (negligible)

Plus one fixed extra: **one LLM call for query expansion**, which is
latency-visible and the only part of retrieval that costs money.

---

## 2. Measured latency

See the "Where the latency goes" table in
[`benchmarks/comparison.md`](../benchmarks/comparison.md) for the per-stage p95
breakdown. The shape to read off it:

- **`dense_only` → `hybrid`** adds a second index lookup. Effectively free.
- **`hybrid` → `hybrid_rerank`** is the single largest jump. This is CPU
  inference over ~40 candidate chunks, and it is where a GPU would change the
  picture most.
- **`hybrid` → `fusion_hybrid`** multiplies the index lookups by six and adds
  the expansion LLM call. On an offline expander the retrieval fan-out alone is
  cheap; with the LLM expander, that one API call dominates the added latency.
- **`full`** pays both, with the shared-encoding optimisation keeping the
  rerank cost well under 6× the `hybrid_rerank` figure.

**Model load is excluded.** BGE takes ~10 s and ColBERT ~16 s to load on first
use; the benchmark calls `pipeline.warmup()` before timing so those do not
contaminate p50/p95. In a served deployment they are paid once per container.

---

## 3. Cost per question (Claude Opus 5)

Opus 5 is **$5 / M input tokens** and **$25 / M output tokens**.

| Call | Input tokens | Output tokens | Cost |
|---|---|---|---|
| Query expansion (1 call, `effort: low`) | ~400 (system prompt + question) | ~150 | ~$0.006 |
| Generation, 8 chunks × ~450 tokens | ~3 900 | ~600 | ~$0.035 |
| **Full pipeline, per question** | ~4 300 | ~750 | **~$0.041** |
| Single-query hybrid (no expansion) | ~3 900 | ~600 | **~$0.035** |

**Query expansion adds roughly 15% to the per-question LLM bill** — about
$0.006. The retrieval fan-out itself adds no API cost at all, because dense,
sparse, and late-interaction inference all run locally.

The generation call dominates, and it is dominated in turn by the retrieved
context. `retrieval.final_top_k` is therefore the strongest cost lever in the
system: going from 8 chunks to 4 roughly halves input tokens and takes the
per-question cost to ~$0.021, while going to 12 pushes it to ~$0.057. Tune that
against the Recall@K column, not by intuition.

Three cheap reductions, in order of leverage:

1. **Run expansion on a smaller model.** Query rewriting is not a reasoning
   task. Claude Haiku 4.5 ($1 / $5 per MTok) does it at roughly a fifth the
   cost — set `query_expansion.model` in `configs/default.yaml`. This is the
   one change I would make first for a production deployment.
2. **Cache the expansion.** Query variants are a pure function of the question.
   A cache keyed on the normalised question eliminates the call entirely for
   repeat traffic, which in a demo or an FAQ-shaped workload is most of it.
3. **Prompt-cache the system prompt.** The generation system prompt is stable;
   the retrieved documents are not, and they sit after it. At ~250 tokens the
   system prompt is below the 512-token minimum cacheable prefix for Opus 5, so
   this only pays off if the prompt grows or if few-shot examples are added.

---

## 4. When the simpler setup is the right call

Single-query hybrid without reranking is the better engineering choice when:

- **Latency budget is under ~1 s** and you are CPU-bound. Late-interaction
  reranking alone will not fit; drop it before dropping the sparse leg.
- **Queries are short, keyword-like, and use corpus vocabulary** — part numbers,
  chemistry names, error codes. Query expansion has little to bridge, and BM25
  is already doing the work.
- **Traffic is high and questions repeat.** Cache the whole answer; the
  pipeline's sophistication is wasted on a cache hit.

The full pipeline earns its cost when questions are natural-language, use
vocabulary that differs from the corpus, and are asked once. That is exactly the
research-literature Q&A case this project targets — and the
`hybrid` → `full` row of the benchmark is where you check whether that claim
holds on your own corpus rather than taking it on faith.

---

## 5. The honest caveat

Everything above is measured on **CPU**, on a **2 033-chunk** corpus, with a
**56-question** evaluation set. Two of those three numbers change the
conclusions:

- **On a GPU**, late-interaction reranking stops being the dominant term and
  the argument for always-on reranking gets much stronger.
- **At 10× the corpus**, dense and sparse retrieval stay roughly flat (both are
  indexed), but candidate lists get noisier, which *raises* the value of
  reranking rather than lowering it.

A 56-question set also means differences of a couple of points in Recall@K are
inside the noise. The ranking of variants is trustworthy; small gaps between
adjacent rows are not.
