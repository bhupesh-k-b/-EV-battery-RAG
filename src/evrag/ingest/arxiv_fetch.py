"""Build a reproducible EV / battery corpus from the arXiv API.

Why arXiv: the corpus needs to be rebuildable by anyone who clones the repo,
and arXiv PDFs are open access. Publisher PDFs sitting on a laptop are neither.

The arXiv API terms ask for at most one request every 3 seconds; we honour that
with an explicit delay rather than hammering the endpoint.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlencode

import requests

from ..types import Paper

ARXIV_API = "http://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
POLITE_DELAY_S = 3.0
USER_AGENT = "ev-battery-rag/0.1 (portfolio project; contact via repo)"


def _slug(text: str, max_len: int = 60) -> str:
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    text = re.sub(r"[\s_-]+", "-", text)
    return text[:max_len].strip("-")


def search_arxiv(query: str, max_results: int, timeout: int = 30) -> list[Paper]:
    """Run one arXiv query and return parsed (not yet downloaded) papers."""
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    url = f"{ARXIV_API}?{urlencode(params)}"
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    papers: list[Paper] = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = (entry.findtext(f"{ATOM}id") or "").strip()
        if not raw_id:
            continue
        # id looks like http://arxiv.org/abs/2103.04567v2
        arxiv_id = raw_id.rsplit("/", 1)[-1]

        pdf_url = ""
        for link in entry.findall(f"{ATOM}link"):
            if link.get("title") == "pdf" or link.get("type") == "application/pdf":
                pdf_url = link.get("href", "")
                break
        if not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

        title = " ".join((entry.findtext(f"{ATOM}title") or "").split())
        papers.append(
            Paper(
                paper_id=f"arxiv:{arxiv_id}",
                title=title,
                authors=[
                    (a.findtext(f"{ATOM}name") or "").strip()
                    for a in entry.findall(f"{ATOM}author")
                ],
                published=(entry.findtext(f"{ATOM}published") or "")[:10],
                abstract=" ".join((entry.findtext(f"{ATOM}summary") or "").split()),
                pdf_path="",  # filled in by download_pdf
                source_url=pdf_url,
                categories=[
                    c.get("term", "") for c in entry.findall(f"{ATOM}category")
                ],
            )
        )
    return papers


def download_pdf(paper: Paper, raw_dir: Path, timeout: int = 60) -> Paper | None:
    """Download one paper's PDF into ``raw_dir``; skip if already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    arxiv_id = paper.paper_id.split(":", 1)[-1]
    filename = f"{arxiv_id}_{_slug(paper.title)}.pdf"
    dest = raw_dir / filename

    if dest.exists() and dest.stat().st_size > 10_000:
        paper.pdf_path = str(dest)
        return paper

    try:
        resp = requests.get(
            paper.source_url, timeout=timeout, headers={"User-Agent": USER_AGENT}
        )
        resp.raise_for_status()
    except requests.RequestException as exc:  # network hiccup on one paper
        print(f"  ! download failed for {paper.paper_id}: {exc}")
        return None

    if not resp.content.startswith(b"%PDF"):
        print(f"  ! not a PDF for {paper.paper_id} (got {len(resp.content)} bytes)")
        return None

    dest.write_bytes(resp.content)
    paper.pdf_path = str(dest)
    return paper


def build_corpus(
    queries: list[str],
    max_per_query: int,
    raw_dir: Path,
    delay_s: float = POLITE_DELAY_S,
) -> list[Paper]:
    """Fetch and download papers for every query, de-duplicating by arXiv id."""
    seen: dict[str, Paper] = {}
    for i, query in enumerate(queries):
        print(f"[{i + 1}/{len(queries)}] arXiv query: {query}")
        try:
            hits = search_arxiv(query, max_per_query)
        except Exception as exc:  # one bad query shouldn't kill the corpus build
            print(f"  ! query failed: {exc}")
            continue
        print(f"  {len(hits)} hits")
        for paper in hits:
            if paper.paper_id in seen:
                continue
            downloaded = download_pdf(paper, raw_dir)
            if downloaded is not None:
                seen[paper.paper_id] = downloaded
                print(f"  + {paper.paper_id}  {paper.title[:70]}")
            time.sleep(0.5)
        if i < len(queries) - 1:
            time.sleep(delay_s)
    return list(seen.values())
