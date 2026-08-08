"""BM25 as sparse vectors, so lexical search runs *inside* the vector DB.

The trick that makes this work is the standard BM25 decomposition. For a query
``q`` and document ``d``::

    score(q, d) = sum over t in q of  IDF(t) * (tf * (k1 + 1))
                                      / (tf + k1 * (1 - b + b * |d| / avgdl))

Only ``IDF(t)`` depends on the query; everything else depends solely on the
document. So we can precompute, per document, a sparse vector whose value for
term ``t`` is the saturation factor::

    w_d(t) = tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))

and, per query, a sparse vector whose value for term ``t`` is ``IDF(t)``. Their
dot product is *exactly* the BM25 score. Qdrant's sparse index computes sparse
dot products natively, so BM25 becomes just another vector in the same
collection as the dense embedding — one store, one query, no separate
Elasticsearch or in-memory ``rank_bm25`` object to keep in sync with the index.

IDF uses the Lucene/Elasticsearch variant, which is always non-negative::

    IDF(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# Small, explicit stoplist. Domain terms (SOC, SOH, C-rate) must never be here.
_STOPWORDS = frozenset(
    """a an and are as at be by for from has have in is it its of on or that the
    to was were will with this these those we our they their he she which what
    when where who whom how why can could should would may might must not no
    than then there here about into over under between among during also such
    been being do does did done using used use uses""".split()
)

# Keep alphanumerics together so lifepo4 and 18650 survive as single tokens
# (Li-ion splits into "li"/"ion", which is fine — both are informative).
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords and 1-char tokens."""
    return [
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    ]


@dataclass
class SparseVector:
    """Qdrant-compatible sparse vector."""

    indices: list[int] = field(default_factory=list)
    values: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.indices)


class BM25Encoder:
    """Fits BM25 statistics on a corpus and emits document/query sparse vectors."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, min_df: int = 1,
                 max_vocab: int = 200_000) -> None:
        self.k1 = k1
        self.b = b
        self.min_df = min_df
        self.max_vocab = max_vocab
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0
        self.n_docs: int = 0

    # --- fitting -----------------------------------------------------------
    def fit(self, documents: list[str]) -> "BM25Encoder":
        """Compute document frequencies, IDF, and average document length."""
        doc_freq: Counter[str] = Counter()
        total_len = 0

        for doc in documents:
            tokens = tokenize(doc)
            total_len += len(tokens)
            doc_freq.update(set(tokens))

        self.n_docs = len(documents)
        self.avgdl = total_len / max(self.n_docs, 1)

        kept = [
            (term, df)
            for term, df in doc_freq.most_common(self.max_vocab)
            if df >= self.min_df
        ]
        self.vocab = {term: i for i, (term, _) in enumerate(sorted(kept))}
        self.idf = {
            term: math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for term, df in kept
        }
        return self

    # --- encoding ----------------------------------------------------------
    def encode_document(self, text: str) -> SparseVector:
        """Document-side vector: BM25 term-frequency saturation weights."""
        tokens = tokenize(text)
        if not tokens:
            return SparseVector()
        doc_len = len(tokens)
        norm = self.k1 * (1.0 - self.b + self.b * doc_len / max(self.avgdl, 1e-9))

        indices: list[int] = []
        values: list[float] = []
        for term, tf in Counter(tokens).items():
            idx = self.vocab.get(term)
            if idx is None:
                continue
            indices.append(idx)
            values.append(tf * (self.k1 + 1.0) / (tf + norm))
        return SparseVector(indices=indices, values=values)

    def encode_query(self, text: str) -> SparseVector:
        """Query-side vector: IDF weights (times query term frequency)."""
        tokens = tokenize(text)
        if not tokens:
            return SparseVector()
        indices: list[int] = []
        values: list[float] = []
        for term, qtf in Counter(tokens).items():
            idx = self.vocab.get(term)
            if idx is None:
                continue  # unseen term matches nothing in the corpus
            indices.append(idx)
            values.append(self.idf[term] * qtf)
        return SparseVector(indices=indices, values=values)

    def score(self, query: str, document: str) -> float:
        """Direct BM25 score — used by tests to verify the decomposition."""
        q = self.encode_query(query)
        d = self.encode_document(document)
        d_map = dict(zip(d.indices, d.values))
        return sum(v * d_map.get(i, 0.0) for i, v in zip(q.indices, q.values))

    # --- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "min_df": self.min_df,
            "max_vocab": self.max_vocab,
            "avgdl": self.avgdl,
            "n_docs": self.n_docs,
            "vocab": self.vocab,
            "idf": self.idf,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Encoder":
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        enc = cls(
            k1=payload["k1"],
            b=payload["b"],
            min_df=payload["min_df"],
            max_vocab=payload["max_vocab"],
        )
        enc.avgdl = payload["avgdl"]
        enc.n_docs = payload["n_docs"]
        enc.vocab = payload["vocab"]
        enc.idf = payload["idf"]
        return enc
