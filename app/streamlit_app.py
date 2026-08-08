"""Streamlit demo for the hybrid RAG-Fusion pipeline.

    streamlit run app/streamlit_app.py

The app exposes the pipeline's internals on purpose: the query variants it
generated, what each retrieval leg returned, and where the latency went. For a
portfolio project that is the interesting part — anyone can show a chat box.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evrag.config import load_config  # noqa: E402
from evrag.pipeline import STANDARD_VARIANTS, PipelineVariant, RAGPipeline  # noqa: E402

st.set_page_config(
    page_title="EV Battery RAG-Fusion",
    page_icon="🔋",
    layout="wide",
)

EXAMPLE_QUESTIONS = [
    "How does fast charging accelerate capacity fade in lithium-ion cells?",
    "What methods are used to estimate state of health from impedance measurements?",
    "What triggers thermal runaway propagation in a battery pack?",
    "How do Kalman filter variants compare for state-of-charge estimation?",
    "What determines whether a retired EV battery is worth reusing?",
]


@st.cache_resource(show_spinner="Loading models and index…")
def get_pipeline():
    """Load the pipeline once per container. Models are the expensive part.

    ``auto_build`` lets a fresh deploy rebuild the Qdrant collection from the
    committed chunks if the prebuilt index is missing or was written by an
    incompatible client version.
    """
    return RAGPipeline(load_config(), auto_build=True)


def render_sources(answer, contexts) -> None:
    """Show citations if the model produced them, else the raw ranked contexts."""
    if answer.citations:
        st.caption(
            "Citations are returned by the API as character spans into specific "
            "chunks — not markers the model wrote itself."
        )
        for citation in sorted(answer.citations, key=lambda c: c.marker):
            pages = (
                f"p.{citation.page_start}"
                if citation.page_start == citation.page_end
                else f"pp.{citation.page_start}–{citation.page_end}"
            )
            with st.expander(f"**[{citation.marker}]** {citation.title[:90]} — {pages}"):
                if citation.cited_text:
                    st.markdown(f"> {' '.join(citation.cited_text.split())}")
                st.caption(f"`{citation.chunk_id}`")
        return

    for i, scored in enumerate(contexts, start=1):
        with st.expander(
            f"**[{i}]** {scored.chunk.citation_label[:90]}  ·  score {scored.score:.4f}"
        ):
            st.write(scored.chunk.text)
            st.caption(f"`{scored.chunk.chunk_id}` · {scored.provenance}")


def main() -> None:
    st.title("🔋 EV & Battery Research — Hybrid RAG-Fusion")
    st.caption(
        "Query expansion → dense + sparse hybrid search → late-interaction "
        "reranking → cross-query fusion → grounded generation"
    )

    cfg = load_config()

    with st.sidebar:
        st.header("Pipeline configuration")

        variant_names = [v.name for v in STANDARD_VARIANTS]
        chosen = st.selectbox(
            "Ablation variant",
            variant_names,
            index=variant_names.index("full"),
            help="The same variants the benchmark compares.",
        )
        base = next(v for v in STANDARD_VARIANTS if v.name == chosen)

        st.markdown("**Stages**")
        use_expansion = st.checkbox("Query expansion (RAG-Fusion)", base.use_expansion)
        use_reranker = st.checkbox("Late-interaction rerank", base.use_reranker)
        mode = st.radio(
            "Retrieval legs",
            ["hybrid", "dense", "sparse"],
            index=["hybrid", "dense", "sparse"].index(base.retrieval_mode),
            horizontal=True,
        )
        n_variants = st.slider("Generated query variants", 0, 8, base.n_variants,
                               disabled=not use_expansion)
        top_k = st.slider("Chunks passed to the generator", 1, 20,
                          cfg.retrieval["final_top_k"])
        do_generate = st.checkbox("Generate an answer", True)

        st.divider()
        if cfg.has_llm:
            st.success("`ANTHROPIC_API_KEY` detected")
            st.caption(f"Generation: `{cfg.generation['model']}`")
        else:
            st.warning("No `ANTHROPIC_API_KEY`")
            st.caption(
                "Retrieval runs in full. Query expansion uses the deterministic "
                "rule-based fallback and no answer is generated."
            )

    variant = PipelineVariant(
        name=chosen,
        retrieval_mode=mode,
        use_expansion=use_expansion,
        use_reranker=use_reranker,
        n_variants=n_variants,
        final_top_k=top_k,
    )

    with st.form("ask"):
        question = st.text_area(
            "Question",
            value=st.session_state.get("question", EXAMPLE_QUESTIONS[0]),
            height=80,
        )
        submitted = st.form_submit_button("Ask", type="primary")

    st.caption("Examples:")
    columns = st.columns(len(EXAMPLE_QUESTIONS))
    for column, example in zip(columns, EXAMPLE_QUESTIONS):
        if column.button(example[:34] + "…", key=example, use_container_width=True):
            st.session_state["question"] = example
            st.rerun()

    if not submitted or not question.strip():
        return

    try:
        pipeline = get_pipeline()
    except RuntimeError as exc:
        st.error(str(exc))
        return

    with st.spinner("Running the pipeline…"):
        answer, trace = pipeline.answer(question, variant, generate=do_generate)

    answer_tab, queries_tab, retrieval_tab, timing_tab = st.tabs(
        ["Answer", "Query variants", "Retrieval detail", "Latency"]
    )

    with answer_tab:
        if answer.text:
            st.markdown(answer.text)
            st.divider()
        st.subheader("Sources")
        render_sources(answer, trace.final)

    with queries_tab:
        st.caption(f"Expansion backend: `{trace.expansion_backend}`")
        st.markdown(
            "Each variant is meant to surface a *different* neighbourhood of "
            "chunks — paraphrase alone would not help."
        )
        for i, query in enumerate(trace.queries):
            label = "original" if i == 0 else f"variant {i}"
            st.markdown(f"**{label}** — {query}")

    with retrieval_tab:
        st.markdown(
            f"**{len(trace.queries)}** quer{'y' if len(trace.queries) == 1 else 'ies'} × "
            f"hybrid search → per-query rerank → cross-query RRF → "
            f"**{len(trace.final)}** final chunks"
        )
        unique = {c.chunk.chunk_id for lst in trace.per_query_hybrid for c in lst}
        st.caption(
            f"{sum(len(lst) for lst in trace.per_query_hybrid)} candidate slots across "
            f"all queries, {len(unique)} unique chunks — the overlap is what makes "
            "the shared reranker encoding pass worthwhile."
        )
        for i, (query, candidates) in enumerate(zip(trace.queries, trace.per_query_hybrid)):
            with st.expander(f"Query {i}: {query[:70]} — {len(candidates)} candidates"):
                for scored in candidates[:10]:
                    st.text(
                        f"{scored.rank:>2}. {scored.score:.4f}  "
                        f"{scored.chunk.citation_label[:70]}"
                    )

    with timing_tab:
        columns = st.columns(len(trace.timings_ms))
        for column, (stage, value) in zip(columns, trace.timings_ms.items()):
            column.metric(stage.replace("_", " "), f"{value:.0f} ms")
        st.bar_chart(
            {k: v for k, v in trace.timings_ms.items()
             if k not in ("retrieval_total", "end_to_end")}
        )
        if answer.usage:
            st.json(answer.usage)


if __name__ == "__main__":
    main()
