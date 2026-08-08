"""Dense (semantic) embeddings via a BGE bi-encoder.

BGE v1.5 models are asymmetric: queries get an instruction prefix, passages do
not. Getting this backwards costs a few points of recall silently, so the
asymmetry is encoded here rather than left to call sites.
"""

from __future__ import annotations

import threading
from functools import lru_cache

import numpy as np

_MODEL_LOCK = threading.Lock()


@lru_cache(maxsize=4)
def _load_model(model_name: str):
    """Load and cache a SentenceTransformer (imports lazily: torch is slow)."""
    from sentence_transformers import SentenceTransformer

    with _MODEL_LOCK:
        return SentenceTransformer(model_name, device="cpu")


class DenseEncoder:
    """Encodes queries and passages into a shared dense vector space."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
        batch_size: int = 16,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.batch_size = batch_size
        self.normalize = normalize
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = _load_model(self.model_name)
        return self._model

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode_passages(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Embed corpus passages. No instruction prefix (BGE asymmetric setup)."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        """Embed search queries, applying the BGE retrieval instruction prefix."""
        if not queries:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefixed = [f"{self.query_instruction}{q}" for q in queries]
        vectors = self.model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)
