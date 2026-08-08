"""ColBERT-style late interaction, used here as the reranker.

**Why not RAGatouille / a full ColBERT index?** RAGatouille exists to build and
serve a *PLAID index* over the whole corpus — an approximate-nearest-neighbour
structure over token embeddings, with a heavy dependency chain (faiss, the
colbert-ai package, ninja-compiled extensions) that is painful on Windows and
on Streamlit Cloud. This pipeline never needs that index: late interaction only
ever scores the ~40 candidates that hybrid search already produced. For a
rerank-only workload, encoding those candidates on the fly and computing MaxSim
directly is both simpler and faster than maintaining a second index, and it
keeps the deployment to `transformers` + `torch`.

The scoring is the real thing, not an approximation of it::

    MaxSim(q, d) = sum over query tokens i of  max over doc tokens j of  q_i . d_j

with the faithful ColBERT v2 encoding conventions: a ``[Q]``/``[D]`` marker
token after ``[CLS]``, query augmentation (queries padded to a fixed length
with ``[MASK]`` tokens, all attended), punctuation masking on the document
side, a learned linear projection to 128 dims, and L2-normalised token vectors.
"""

from __future__ import annotations

import string
import threading
from functools import lru_cache

import numpy as np

_LOAD_LOCK = threading.Lock()

QUERY_MARKER = "[unused0]"
DOC_MARKER = "[unused1]"


def _load_projection(model_name: str, hidden_size: int, out_dim: int):
    """Fetch ColBERT's learned linear projection from the checkpoint.

    The ColBERT checkpoint is a BERT encoder plus a bias-free ``linear`` layer
    that projects 768-dim contextual token states down to 128 dims.
    ``AutoModel`` loads only the BERT half and silently drops ``linear.weight``,
    so we pull it out of the raw state dict ourselves.

    Returns ``None`` if the weight cannot be found, in which case the caller
    falls back to unprojected token embeddings (still a valid late-interaction
    scorer, just not the trained one).
    """
    import torch
    from huggingface_hub import list_repo_files, hf_hub_download

    try:
        files = list_repo_files(model_name)
    except Exception as exc:
        print(f"  ! could not list files for {model_name}: {exc}")
        return None

    state: dict | None = None
    for candidate in ("model.safetensors", "pytorch_model.bin"):
        if candidate not in files:
            continue
        try:
            path = hf_hub_download(model_name, candidate)
            if candidate.endswith(".safetensors"):
                from safetensors.torch import load_file

                state = load_file(path)
            else:
                state = torch.load(path, map_location="cpu", weights_only=True)
            break
        except Exception as exc:
            print(f"  ! could not read {candidate}: {exc}")

    if not state:
        return None

    for key in ("linear.weight", "model.linear.weight", "colbert.linear.weight"):
        if key in state:
            weight = state[key]
            if tuple(weight.shape) != (out_dim, hidden_size):
                print(f"  ! unexpected projection shape {tuple(weight.shape)}")
                return None
            layer = torch.nn.Linear(hidden_size, out_dim, bias=False)
            layer.weight.data.copy_(weight)
            layer.eval()
            return layer

    print(f"  ! no linear projection found in {model_name}")
    return None


@lru_cache(maxsize=2)
def _load_backbone(model_name: str, out_dim: int):
    """Load tokenizer + encoder + projection once per process."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    with _LOAD_LOCK:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model.eval()
        projection = _load_projection(model_name, model.config.hidden_size, out_dim)
        torch.set_grad_enabled(False)
        return tokenizer, model, projection


class LateInteractionEncoder:
    """Encodes text into per-token vectors and scores query/doc pairs by MaxSim."""

    def __init__(
        self,
        model_name: str = "colbert-ir/colbertv2.0",
        projection_dim: int = 128,
        query_max_tokens: int = 32,
        doc_max_tokens: int = 300,
        batch_size: int = 8,
    ) -> None:
        self.model_name = model_name
        self.projection_dim = projection_dim
        self.query_max_tokens = query_max_tokens
        self.doc_max_tokens = doc_max_tokens
        self.batch_size = batch_size
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self.tokenizer, self.model, self.projection = _load_backbone(
            self.model_name, self.projection_dim
        )
        self.mask_token_id = self.tokenizer.mask_token_id
        self.q_marker_id = self.tokenizer.convert_tokens_to_ids(QUERY_MARKER)
        self.d_marker_id = self.tokenizer.convert_tokens_to_ids(DOC_MARKER)
        # Document-side punctuation masking (ColBERT drops punctuation tokens).
        self.punct_ids = {
            self.tokenizer.convert_tokens_to_ids(ch)
            for ch in string.punctuation
            if self.tokenizer.convert_tokens_to_ids(ch) != self.tokenizer.unk_token_id
        }
        self._loaded = True

    # --- encoding ----------------------------------------------------------
    def _encode(self, texts: list[str], is_query: bool) -> list[np.ndarray]:
        """Return one ``(n_tokens, dim)`` L2-normalised array per input text."""
        import torch

        self._ensure_loaded()
        if not texts:
            return []

        marker_id = self.q_marker_id if is_query else self.d_marker_id
        max_len = self.query_max_tokens if is_query else self.doc_max_tokens

        outputs: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            # ColBERT reserves position 1 for the [Q]/[D] marker by prefixing
            # a throwaway ". " token and then overwriting its id.
            prefixed = [". " + t for t in batch]
            enc = self.tokenizer(
                prefixed,
                padding="max_length" if is_query else "longest",
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]
            input_ids[:, 1] = marker_id

            if is_query:
                # Query augmentation: pad slots become [MASK] and ARE attended.
                pad_slots = attention_mask == 0
                input_ids[pad_slots] = self.mask_token_id
                attention_mask = torch.ones_like(attention_mask)
                keep_mask = torch.ones_like(attention_mask, dtype=torch.bool)
            else:
                keep_mask = attention_mask.bool()
                for pid in self.punct_ids:
                    keep_mask &= input_ids != pid

            hidden = self.model(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
            if self.projection is not None:
                hidden = self.projection(hidden)
            hidden = torch.nn.functional.normalize(hidden, p=2, dim=-1)

            for row, mask_row in zip(hidden, keep_mask):
                kept = row[mask_row]
                if kept.shape[0] == 0:  # degenerate input (e.g. all punctuation)
                    kept = row[:1]
                outputs.append(kept.detach().cpu().numpy().astype(np.float32))

        return outputs

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode([query], is_query=True)[0]

    def encode_documents(self, texts: list[str]) -> list[np.ndarray]:
        return self._encode(texts, is_query=False)

    # --- scoring -----------------------------------------------------------
    @staticmethod
    def maxsim(query_vecs: np.ndarray, doc_vecs: np.ndarray) -> float:
        """MaxSim: for each query token, take its best-matching document token."""
        if query_vecs.size == 0 or doc_vecs.size == 0:
            return 0.0
        similarity = query_vecs @ doc_vecs.T          # (n_q, n_d)
        return float(similarity.max(axis=1).sum())

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Score one query against many documents. Encodes the query once."""
        if not documents:
            return []
        query_vecs = self.encode_query(query)
        doc_vecs = self.encode_documents(documents)
        return [self.maxsim(query_vecs, d) for d in doc_vecs]
