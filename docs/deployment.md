# Deploying the demo

## Streamlit Community Cloud

1. Push this repo to GitHub. The committed `data/processed/` (~4 MB) and
   `data/index/` (~16 MB) are what let the app boot without a corpus rebuild;
   `data/raw/` (the ~180 MB of PDFs) is deliberately excluded and is
   regenerable with `scripts/ingest_corpus.py`.
2. On [share.streamlit.io](https://share.streamlit.io), create an app pointing
   at `app/streamlit_app.py` on your default branch.
3. Add the API key under **Settings → Secrets**:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
   Streamlit exposes secrets as environment variables, which is exactly where
   `Config.anthropic_api_key` looks — no code change needed.
4. First boot downloads the embedding models (~130 MB for BGE). If the
   prebuilt Qdrant collection cannot be opened by the container's
   `qdrant-client` version, `RAGPipeline(auto_build=True)` rebuilds it from
   the committed chunks; that adds ~3 minutes once per container.

### The memory constraint, stated honestly

Community Cloud gives each app **1 GB of RAM**. The resident set is roughly:

| Component | Approx. RSS |
|---|---|
| Python + torch (CPU) | ~350 MB |
| BGE-small (33 M params) | ~130 MB |
| Qdrant embedded, 2 033 chunks | ~60 MB |
| **Subtotal — dense + sparse hybrid** | **~540 MB** |
| ColBERT v2 (110 M params, BERT-base) | ~450 MB |
| **Total with reranking enabled** | **~990 MB** |

Hybrid retrieval fits comfortably. Enabling late-interaction reranking puts the
container at the edge of the limit, and it will occasionally be OOM-killed.
The reranker is lazy-loaded — it costs nothing until a query actually uses it —
so the app stays up either way, but treat rerank-on as unreliable at 1 GB.

Three ways to handle it, in order of preference:

1. **Deploy somewhere with ≥2 GB** (Hugging Face Spaces, Render, Fly.io, a
   small VM). Everything works, nothing is disabled.
2. **Default the deployed app to rerank off** and let visitors opt in, accepting
   the occasional restart. Set `use_reranker` off in the sidebar defaults.
3. **Swap in a smaller late-interaction model** — e.g.
   `answerdotai/answerai-colbert-small-v1` (33 M) via
   `embeddings.late_interaction.model` in `configs/default.yaml`. Note that
   its learned projection is stored as a separate sentence-transformers Dense
   module rather than a root-level `linear.weight`, so
   `_load_projection` will not find it and will fall back to unprojected token
   embeddings — still a working MaxSim reranker, but not the trained
   projection, and worth re-benchmarking before trusting.

## Local

```bash
streamlit run app/streamlit_app.py
```

Embedded Qdrant takes an **exclusive lock** on `data/index/`. The Streamlit app
and a benchmark run cannot both hold it — stop one before starting the other,
or point the benchmark at a copied index directory.

## Hosted Qdrant

To move off embedded mode, pass a URL instead of a path:

```python
VectorStore(url="https://xyz.cloud.qdrant.io:6333", api_key=..., collection=...)
```

Nothing else in the pipeline changes; the named-vector schema is identical.
