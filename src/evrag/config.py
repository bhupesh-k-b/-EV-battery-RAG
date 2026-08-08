"""Typed configuration loading.

The whole pipeline is driven by ``configs/default.yaml``. Benchmark
configurations are expressed as shallow dict overlays on top of that file
(see :mod:`evrag.eval.benchmark`), which is why :func:`load_config` accepts an
``overrides`` mapping rather than requiring a separate file per variant.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml
from dotenv import load_dotenv

# Repo root = three levels up from this file (src/evrag/config.py).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def _resolve(path_like: str | Path) -> Path:
    """Resolve a config path relative to the repo root unless it is absolute."""
    p = Path(path_like)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _deep_merge(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` into ``base`` and return a new dict."""
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass
class Config:
    """Thin typed wrapper around the parsed YAML tree.

    Sections are exposed as plain dicts (``cfg.retrieval["final_top_k"]``)
    because the tree is shallow and stable; the wrapper exists mainly to give
    the pipeline a single place to resolve paths and API credentials.
    """

    raw: dict[str, Any] = field(repr=False)

    # --- section accessors -------------------------------------------------
    @property
    def corpus(self) -> dict[str, Any]:
        return self.raw["corpus"]

    @property
    def chunking(self) -> dict[str, Any]:
        return self.raw["chunking"]

    @property
    def embeddings(self) -> dict[str, Any]:
        return self.raw["embeddings"]

    @property
    def sparse(self) -> dict[str, Any]:
        return self.raw["sparse"]

    @property
    def index(self) -> dict[str, Any]:
        return self.raw["index"]

    @property
    def retrieval(self) -> dict[str, Any]:
        return self.raw["retrieval"]

    @property
    def query_expansion(self) -> dict[str, Any]:
        return self.raw["query_expansion"]

    @property
    def generation(self) -> dict[str, Any]:
        return self.raw["generation"]

    @property
    def eval(self) -> dict[str, Any]:
        return self.raw["eval"]

    # --- resolved paths ----------------------------------------------------
    @property
    def raw_dir(self) -> Path:
        return _resolve(self.corpus["raw_dir"])

    @property
    def processed_dir(self) -> Path:
        return _resolve(self.corpus["processed_dir"])

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"

    @property
    def papers_path(self) -> Path:
        return self.processed_dir / "papers.jsonl"

    @property
    def index_path(self) -> Path:
        return _resolve(self.index["path"])

    @property
    def bm25_stats_path(self) -> Path:
        return self.processed_dir / "bm25_stats.json"

    @property
    def questions_path(self) -> Path:
        return _resolve(self.eval["questions_path"])

    @property
    def results_dir(self) -> Path:
        return _resolve(self.eval["results_dir"])

    # --- credentials -------------------------------------------------------
    @property
    def anthropic_api_key(self) -> str | None:
        """Return the Anthropic key if one is configured, else ``None``.

        A missing key is a supported state: query expansion falls back to
        deterministic rule-based variants and generation is skipped, so the
        entire retrieval half of the pipeline stays runnable and benchmarkable
        offline.
        """
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        return key or None

    @property
    def has_llm(self) -> bool:
        return self.anthropic_api_key is not None

    def with_overrides(self, overrides: Mapping[str, Any]) -> "Config":
        return Config(_deep_merge(self.raw, overrides))


def load_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Load the YAML config, apply ``overrides``, and load ``.env``."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    cfg_path = _resolve(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if overrides:
        raw = _deep_merge(raw, overrides)
    return Config(raw)
