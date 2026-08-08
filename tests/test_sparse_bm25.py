"""Validate the BM25 sparse-vector decomposition.

The claim this module makes is precise: the dot product of our query-side and
document-side sparse vectors *is* the BM25 score. These tests check that claim
two ways — against a hand-computed value, and against `rank_bm25` as an
independent reference implementation.
"""

from __future__ import annotations

import math

import pytest

from evrag.embed.sparse import BM25Encoder, tokenize

CORPUS = [
    "Lithium-ion battery state of health estimation using electrochemical impedance spectroscopy",
    "Fast charging protocols for electric vehicle lithium-ion cells under thermal constraints",
    "Thermal runaway propagation in large format battery packs",
    "State of charge estimation with an extended Kalman filter for lithium-ion cells",
    "Second-life applications and recycling pathways for electric vehicle batteries",
    "Capacity fade and degradation mechanisms in lithium iron phosphate cells",
]


def test_tokenizer_keeps_domain_terms():
    tokens = tokenize("SOH of a LiFePO4 18650 cell at 2C is 87%")
    assert "lifepo4" in tokens
    assert "18650" in tokens
    assert "soh" in tokens
    # Stopwords and single characters are dropped.
    assert "of" not in tokens
    assert "a" not in tokens


def test_idf_is_non_negative():
    """The Lucene IDF variant must never go negative, even for a term in every doc."""
    encoder = BM25Encoder().fit(["battery cell", "battery pack", "battery module"])
    assert encoder.idf["battery"] >= 0.0


def test_dot_product_equals_hand_computed_bm25():
    """One term, one document, computed by hand from the BM25 formula."""
    corpus = ["alpha beta gamma", "beta delta", "gamma delta epsilon"]
    k1, b = 1.5, 0.75
    encoder = BM25Encoder(k1=k1, b=b).fit(corpus)

    # "alpha" appears in 1 of 3 documents; doc 0 has 3 tokens; avgdl is 8/3.
    n_docs, df, tf, doc_len = 3, 1, 1, 3
    avgdl = 8 / 3
    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
    expected = idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / avgdl))

    assert encoder.avgdl == pytest.approx(avgdl)
    assert encoder.score("alpha", corpus[0]) == pytest.approx(expected, rel=1e-9)


def test_unseen_query_terms_score_zero():
    encoder = BM25Encoder().fit(CORPUS)
    assert encoder.score("supercapacitor flywheel", CORPUS[0]) == pytest.approx(0.0)


def test_sparse_vectors_are_actually_sparse():
    encoder = BM25Encoder().fit(CORPUS)
    doc_vec = encoder.encode_document(CORPUS[0])
    assert 0 < len(doc_vec) < len(encoder.vocab)
    assert len(doc_vec.indices) == len(doc_vec.values)
    assert all(v > 0 for v in doc_vec.values)


def test_ranking_agrees_with_rank_bm25_reference():
    """Independent check: our ranking must match a reference BM25 implementation.

    Scores differ (rank_bm25's BM25Okapi uses the unsmoothed Robertson IDF,
    which can go negative; we use the Lucene variant), so we compare the
    induced *ordering*, which is what a retriever actually consumes.
    """
    rank_bm25 = pytest.importorskip("rank_bm25")

    encoder = BM25Encoder().fit(CORPUS)
    reference = rank_bm25.BM25Okapi([tokenize(d) for d in CORPUS], k1=1.5, b=0.75)

    for query in [
        "state of health estimation",
        "lithium ion thermal",
        "electric vehicle recycling",
        "capacity degradation lithium iron phosphate",
    ]:
        ours = [encoder.score(query, d) for d in CORPUS]
        theirs = list(reference.get_scores(tokenize(query)))

        our_order = sorted(range(len(CORPUS)), key=lambda i: -ours[i])
        their_order = sorted(range(len(CORPUS)), key=lambda i: -theirs[i])

        # The top-ranked document must agree; both implementations must also
        # agree on which documents match at all.
        assert our_order[0] == their_order[0], f"top-1 mismatch for {query!r}"
        assert {i for i in range(len(CORPUS)) if ours[i] > 0} == {
            i for i in range(len(CORPUS)) if theirs[i] > 0
        }, f"match set mismatch for {query!r}"


def test_save_and_load_roundtrip(tmp_path):
    encoder = BM25Encoder().fit(CORPUS)
    path = tmp_path / "bm25.json"
    encoder.save(path)

    restored = BM25Encoder.load(path)
    assert restored.vocab == encoder.vocab
    assert restored.avgdl == pytest.approx(encoder.avgdl)
    query = "lithium ion state of health"
    for doc in CORPUS:
        assert restored.score(query, doc) == pytest.approx(encoder.score(query, doc))
