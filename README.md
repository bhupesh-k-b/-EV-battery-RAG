# Hybrid RAG-Fusion over EV & Battery Research

A retrieval-augmented question-answering system for electric-vehicle and
lithium-ion battery literature. It combines **query expansion (RAG-Fusion)**,
**hybrid dense + sparse retrieval**, **ColBERT-style late-interaction
reranking**, and **two-level reciprocal rank fusion**, and it ships with a
three-layer evaluation harness that measures whether any of that actually helps.

The benchmark table is in [`benchmarks/comparison.md`](benchmarks/comparison.md).

---

## Problem

Answering a technical question over research papers fails in two different
ways, and they need different fixes.

**Vocabulary mismatch.** A user asks "why do EV batteries wear out faster when
you fast charge?" The paper says "lithium plating at high C-rates accelerates
capacity fade." A dense embedding bridges some of that gap; BM25 bridges none of
it. But BM25 is the only thing that reliably retrieves `LiFePO4`, `18650`, or
`SOH` — exact tokens a dense model happily blurs into its neighbours. Neither
retriever dominates, which is the case for using both.

**Single-phrasing bias.** A question is one point in embedding space. The
passages that answer it are scattered — one in a Methods section using
mathematical language, one in a Results discussion using empirical language.
Retrieving from six different phrasings of the same question covers more of
that space than retrieving six times as deeply from one.

This project implements both fixes and then measures each one's contribution
separately, because "we added a reranker and things felt better" is not a result.

---

## Architecture

```mermaid
flowchart TD
    Q["User question"] --> QE["1 · Query expansion<br/>LLM → 5 variants"]
    QE --> V["6 query variants<br/>(1 original + 5 generated)"]

    V --> R["2/3 · Per-variant hybrid search"]

    subgraph R [" "]
      direction LR
      D["Dense<br/>BGE-small<br/>cosine"] --> F1["RRF"]
      S["Sparse<br/>BM25<br/>dot product"] --> F1
    end

    F1 --> C["6 candidate lists<br/>(~40 chunks each)"]
    C --> RR["4 · Late-interaction rerank<br/>ColBERT MaxSim<br/>(shared doc encoding)"]
    RR --> F2["5 · Cross-variant RRF"]
    F2 --> TOP["Top-K chunks"]
    TOP --> G["6 · Generation<br/>LLM + numbered sources"]
    G --> A["Answer with<br/>chunk-level citations"]
```

Both fusion points use **Reciprocal Rank Fusion**, which combines ranked lists
using ranks only:

```
RRF(d) = Σ_lists  1 / (k + rank_L(d))
```

That is the whole reason it appears twice. Cosine similarity, BM25 scores, and
MaxSim scores live on unrelated, unnormalised scales — any score-weighted
combination needs a calibration constant that has to be re-tuned every time a
model or a corpus changes. RRF needs none.

### Stage by stage

| # | Stage | Implementation | Module |
|---|---|---|---|
| 1 | Query expansion | Gemini returning JSON; deterministic rule-based fallback offline | `query/expansion.py` |
| 2 | Dense retrieval | `BAAI/bge-small-en-v1.5`, cosine, asymmetric query instruction prefix | `embed/dense.py` |
| 2 | Sparse retrieval | BM25 decomposed into sparse vectors, served by Qdrant | `embed/sparse.py` |
| 3 | Per-query fusion | RRF over the dense and sparse lists | `fuse/rrf.py` |
| 4 | Reranking | ColBERT v2 MaxSim over token embeddings | `rerank/late_interaction.py` |
| 5 | Cross-query fusion | RRF over the six reranked lists | `fuse/rrf.py` |
| 6 | Generation | Gemini over numbered sources, `[n]` markers parsed back to chunks | `generate/answerer.py` |

---

## Design decisions worth defending

**BM25 lives inside the vector database, not beside it.** The usual hybrid setup
keeps a `rank_bm25` object in memory next to the vector index, which means two
stores to keep in sync and a lexical index that vanishes on restart. Instead,
BM25 is decomposed into its query-side and document-side factors:

```
score(q,d) = Σ_t  IDF(t)  ×  tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))
             └── query ──┘  └────────── document ──────────┘
```

Only IDF depends on the query. So each document gets a sparse vector of
saturation weights, each query a sparse vector of IDFs, and their **dot product
is exactly the BM25 score** — which is a primitive Qdrant computes natively.
One store, one set of payloads, no drift. `tests/test_sparse_bm25.py` verifies
the decomposition against a hand-computed value and cross-checks the ranking
against `rank_bm25`.

**Late interaction is the reranker, and nothing is stacked on top of it.**
A cross-encoder would re-run a full transformer forward pass over every
(query, chunk) pair, roughly doubling rerank latency. MaxSim already captures
the token-level interaction that a bi-encoder's single pooled vector discards.
At this candidate-list size, stacking both buys latency you can measure and
accuracy you mostly cannot.

**ColBERT without RAGatouille.** RAGatouille exists to build and serve a PLAID
index over token embeddings for the *whole corpus*, and it drags in `faiss`,
`colbert-ai`, and ninja-compiled extensions. This pipeline only ever scores the
~40 candidates hybrid search already found, so it encodes those on the fly and
computes MaxSim directly — `transformers` + `torch`, nothing else. The scoring
is faithful ColBERT v2: `[Q]`/`[D]` marker tokens, query augmentation with
`[MASK]` padding, punctuation masking, the checkpoint's learned 128-dim
projection, L2-normalised token vectors.

**The reranker encodes each candidate once, not once per query variant.**
Six variants × ~40 candidates is 240 document forward passes if written
naively. The candidate lists overlap heavily *by construction* — that overlap
is what RAG-Fusion is for — so the union is far smaller. Encoding the union
once and reusing the token embeddings across all six queries turns the
dominant cost of this stage into a matrix multiply.

**Citations are model-reported, and the parser is what bounds the damage.**
Each chunk goes to the model as a numbered source and comes back cited as
`[n]`. That is weaker than it sounds and the weakness is worth naming: the
model chooses the number, so it can attach the wrong one to a sentence or omit
it. `_parse_citations` therefore keeps a marker only if it indexes a chunk that
was actually retrieved — a `[47]` against eight sources is dropped, not
rendered — and each chunk yields at most one entry. What that buys is narrow:
every marker shown points at a real passage. It does *not* establish that the
passage supports the sentence. Which is precisely why the Layer 2 faithfulness
metric re-judges the answer against the contexts rather than counting markers;
if it trusted them, it would be measuring the model's own bookkeeping.

**Qdrant runs embedded.** `QdrantClient(path=...)` means no Docker daemon for a
clone-and-run README and no external service for a Streamlit Cloud deploy. The
same code points at a hosted Qdrant by passing a URL. (Embedded mode takes an
exclusive lock on the index directory — the benchmark and the app cannot both
hold it open.)

**The pipeline runs without an API key.** Query expansion falls back to a
deterministic rule-based expander (acronym expansion via a domain glossary,
keyword stripping, definitional reframing), and generation is skipped. The
entire retrieval half stays runnable, testable, and benchmarkable offline —
which is also what makes the Layer 1 benchmark free to run.

---

## Evaluation: three layers, deliberately not conflated

A single "RAG score" hides the failure it is supposed to expose. A fluent,
perfectly-cited answer built on the wrong three chunks scores *well* on
faithfulness — it is faithful to what it was given — and only a
retrieval-component metric reveals the problem.

| Layer | Measures | Metrics | Needs an API key? |
|---|---|---|---|
| **1 · Retrieval** | Are the right chunks found at all? | Recall@K, MRR, NDCG@K, Precision@K, Hit-rate@K | No |
| **2 · Generation** | Is the answer grounded in what was retrieved? | Faithfulness, answer relevancy, context precision, context recall | Yes |
| **3 · User experience** | Is it fast and useful? | p50/p95 end-to-end latency, per-stage breakdown, 1–5 relevance and helpfulness rating | Partly |

Layer 2 implements the four RAGAS metric *definitions* directly against the
LLM API rather than importing `ragas`. The package pulls in LangChain and
`datasets` for four metrics whose definitions fit on one screen, and a number
you cannot explain is not a number you can defend in a review. The judge prompts
are in `eval/generation_metrics.py`; an optional
[`eval/ragas_adapter.py`](src/evrag/eval/ragas_adapter.py) cross-checks against
the real library for anyone who wants it.

### The question set

`scripts/build_eval_set.py` generates held-out questions in one of two modes:

- **`llm`** — the model reads a sampled chunk and writes a natural question it
  answers, explicitly instructed *not* to reuse the passage's phrasing. This is
  the mode to report.
- **`ict`** — Inverse Cloze Task (Lee et al. 2019): a sentence is removed from
  a chunk and used as the query, with that chunk as the gold target. No API key
  required and fully deterministic — but an **easier** benchmark, because the
  query shares surface vocabulary with its target, which flatters lexical
  retrieval. The benchmark records which mode produced the set so the numbers
  are never read without that caveat.

Ground truth is the single chunk a question was generated from. This understates
absolute recall — other chunks in the same paper may legitimately answer the
question — but it is consistent across variants, and comparison is the point.

### The ablation ladder

Each row adds exactly one mechanism, so a delta is attributable:

| Variant | Configuration |
|---|---|
| `dense_only` | dense retrieval, 1 query, no rerank |
| `sparse_only` | BM25 only, 1 query, no rerank |
| `hybrid` | dense + sparse RRF, 1 query, no rerank |
| `hybrid_rerank` | + late-interaction reranking |
| `fusion_hybrid` | hybrid + 6 query variants, no rerank |
| `full` | everything |

---

## Setup

Requires Python 3.10+.

```bash
git clone <this-repo> && cd ev-battery-rag
python -m venv .venv && .venv/Scripts/activate      # Windows
# source .venv/bin/activate                          # macOS / Linux

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e . --no-deps

cp .env.example .env        # optional: add GOOGLE_API_KEY
```

Build the corpus and index (~10 minutes on CPU; downloads ~60 open-access
arXiv papers and two models):

```bash
python scripts/ingest_corpus.py     # arXiv -> PDFs -> chunks
python scripts/build_index.py       # embed + BM25 + load Qdrant
```

Ask something:

```bash
python scripts/ask.py "How does fast charging accelerate capacity fade?"
python scripts/ask.py "..." --variant dense_only --no-generate --trace
```

Run the demo:

```bash
streamlit run app/streamlit_app.py
```

Benchmark:

```bash
python scripts/build_eval_set.py --n 60
python scripts/run_benchmark.py --no-generate     # Layer 1 + 3, no API cost
python scripts/run_benchmark.py --limit 25        # all three layers
```

Tests:

```bash
python -m pytest tests/ -q
```

---

## Repository layout

```
src/evrag/
  config.py              typed YAML config; benchmark variants are overlays on it
  types.py               Paper, Chunk, ScoredChunk, Citation, Answer
  pipeline.py            the six stages wired together + PipelineVariant flags
  ingest/                arXiv fetch, PDF extraction, section-aware chunking
  embed/                 dense (BGE), sparse (BM25), late interaction (ColBERT)
  index/                 Qdrant store with dense + sparse named vectors
  retrieve/              per-query hybrid search
  fuse/                  reciprocal rank fusion
  rerank/                late-interaction reranker
  query/                 RAG-Fusion query expansion
  generate/              grounded generation with native citations
  eval/                  the three metric layers + benchmark harness
scripts/                 ingest, build index, build eval set, ask, benchmark
app/streamlit_app.py     demo UI exposing the pipeline internals
configs/default.yaml     every tunable in one place
benchmarks/              comparison.md, results.csv, results.json
docs/latency-and-cost.md the 6-variant × 3-embedding cost analysis
```

---

## What worked

**Hybrid retrieval is doing real work, not decorating the diagram.** On a
sample query the dense and sparse legs returned 30 candidates each with only
**10 in common** — two-thirds of each leg's results were invisible to the other.
That is the empirical case for fusing them, and it is the first thing I would
check before adding hybrid search to any new corpus.

**Sharing the reranker's document encoding across query variants.** Written
naively, 6 variants × 40 candidates is 240 BERT forward passes per question and
reranking dominates everything else. Encoding the union of the candidate lists
once and reusing the token embeddings turns the per-variant cost into a matrix
multiply. This is the single optimisation that makes 6-variant fusion viable on
CPU at all.

**Pulling ColBERT's projection out of the checkpoint by hand.** `AutoModel`
loads the BERT half of `colbert-ir/colbertv2.0` and *silently discards*
`linear.weight` — the trained 768→128 projection. It reports it as `UNEXPECTED`
and carries on. Without noticing that, you get a reranker that runs, produces
plausible-looking scores, and is quietly not the model you think it is.

**Testing the BM25 decomposition against an independent implementation.**
Claiming "the sparse dot product equals the BM25 score" is easy; the test
against a hand-computed value plus a `rank_bm25` cross-check is what makes it
true. This caught the IDF variant choice (Lucene's always-non-negative form vs
Okapi's, which can go negative and needs an epsilon hack).

## What I would improve next

**Highest value first:**

1. **Regenerate the eval set in `llm` mode.** The committed set is ICT, whose
   queries share vocabulary with their target chunk and therefore flatter
   lexical retrieval. Natural questions would compress `sparse_only` and widen
   the gap that query expansion is supposed to close. This is the single change
   that would most improve confidence in the table.
2. **Graded, multi-chunk ground truth.** Relevance is currently binary with one
   gold chunk per question, which understates recall — other chunks in the same
   paper often answer the question too. Graded labels (2.0 source, 1.0
   same-section neighbour) would make NDCG mean what it should.
3. **A bigger question set.** At 56 questions, gaps of a couple of points
   between adjacent rows are inside the noise. 300+ would let me report
   confidence intervals instead of point estimates.

**Retrieval quality:**

4. **MMR instead of the per-paper cap.** The current diversity control is a
   blunt count. Maximal Marginal Relevance would diversify on *embedding
   distance* — catching two near-duplicate chunks from different papers, which
   the cap cannot see.
5. **Keep tables and figure captions.** The PDF extractor drops mostly-numeric
   blocks as layout noise, which throws away exactly the cells where
   experimental conditions live. A table-aware extraction path would recover
   some of the most citable content in these papers.
6. **Metadata filtering.** Chunks carry publication year, section, and paper id
   but nothing filters on them. "Only papers after 2022" is a Qdrant payload
   filter away and is the kind of thing a real user asks for immediately.

**Cost and latency:**

7. **Route queries instead of always expanding.** Short keyword-like queries
   gain little from expansion and pay an LLM call for it. A cheap classifier
   deciding whether to expand would cut cost on exactly the traffic that
   doesn't benefit.
8. **Cache query expansions.** Variants are a pure function of the question;
   repeat traffic should never pay for them twice.
9. **ONNX or a GPU for the reranker.** Late interaction is the dominant CPU
   cost. It is also the stage that would benefit most from either.

**Operational:**

10. **Move off embedded Qdrant.** The exclusive directory lock means the app
    and a benchmark run cannot coexist. A hosted instance removes that and the
    schema is already identical.

## Further reading in this repo

- [`benchmarks/comparison.md`](benchmarks/comparison.md) — what each stage buys,
  across all three metric layers
- [`docs/latency-and-cost.md`](docs/latency-and-cost.md) — the cost of 6
  variants × 3 embedding types vs. a single-query hybrid setup
- [`docs/deployment.md`](docs/deployment.md) — Streamlit Cloud deploy, including
  the memory ceiling and what to do about it
