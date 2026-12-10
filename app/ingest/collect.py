"""
app/ingest/collect.py

Step 3: search the web (Tavily), fetch each page, extract clean text
(trafilatura), and save SourceRecord JSON files to data/raw/.

Run from the project root:
    uv run python -m app.ingest.collect --max-sources 10
    uv run python -m app.ingest.collect -q "history of retrieval augmented generation" --max-sources 5
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
from datetime import date
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import trafilatura
from dotenv import load_dotenv
from tavily import TavilyClient

from app.schemas.models import SourceRecord, SourceType

load_dotenv()

RAW_DIR = Path("data/raw")
MIN_CHARS = 500          # skip pages with almost no text
MAX_CHARS = 60_000       # keep a sane upper bound per source

DEFAULT_QUERIES = [
    "Retrieval-Augmented Generation original paper 2020",
    "history and evolution of RAG architectures",
    "RAG milestones advanced RAG 2023 2024 agentic RAG",
    "GraphRAG announcement and release",
    "long context models vs RAG debate",
]


def classify_source(url: str) -> SourceType:
    host = urlparse(url).netloc.lower()
    if "arxiv.org" in host or "aclanthology.org" in host or "openreview.net" in host:
        return SourceType.PAPER
    if "web.archive.org" in host:
        return SourceType.ARCHIVE
    if any(k in host for k in ("openai.com", "anthropic.com", "blog.google",
                               "ai.meta.com", "microsoft.com", "aws.amazon.com",
                               "langchain.com", "llamaindex.ai", "huggingface.co")):
        return SourceType.OFFICIAL_BLOG
    if "github.com" in host:
        return SourceType.RELEASE_NOTES
    return SourceType.OTHER


def parse_date(value: Optional[str]) -> Optional[date]:
    """Return a date only if the metadata really gave one. Never guess."""
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def arxiv_date(html: str) -> Optional[date]:
    """arXiv abs pages carry the first-submission date in a citation_date meta tag."""
    m = re.search(r'name="citation_date"\s+content="(\d{4})/(\d{2})/(\d{2})"', html)
    if not m:
        return None
    try:
        return date(int(m[1]), int(m[2]), int(m[3]))
    except ValueError:
        return None


def fetch_source(url: str) -> Optional[SourceRecord]:
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        return None
    text = trafilatura.extract(
        downloaded, include_comments=False, include_tables=False
    )
    if not text or len(text) < MIN_CHARS:
        return None
    meta = trafilatura.extract_metadata(downloaded)
    published = parse_date(meta.date if meta else None)
    if "arxiv.org" in url:
        published = arxiv_date(downloaded) or published
    return SourceRecord(
        url=url,
        title=(meta.title if meta and meta.title else url),
        publisher=(meta.sitename if meta else None) or urlparse(url).netloc,
        published_at=published,
        source_type=classify_source(url),
        content=text[:MAX_CHARS],
    )


def collect(queries: list[str], max_sources: int, urls: list[str] | None = None) -> list[SourceRecord]:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise SystemExit("TAVILY_API_KEY is missing. Add it to your .env file.")
    client = TavilyClient(api_key=api_key)

    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    sources: list[SourceRecord] = []

    # Seed URLs first (primary sources you chose by hand, e.g. arXiv papers)
    for url in urls or []:
        url = url.split("#")[0].rstrip("/")
        seen_urls.add(url)
        src = fetch_source(url)
        if src is None:
            print(f"  - seed skipped (no usable text): {url}")
            continue
        seen_hashes.add(hashlib.sha256(src.content[:5000].encode()).hexdigest())
        sources.append(src)
        print(f"  * seed {src.published_at or 'no-date'} | {src.source_type.value:13} | {src.title[:70]}")

    for query in queries:
        if len(sources) >= max_sources:
            break
        print(f"\n[search] {query}")
        results = client.search(query=query, max_results=8, search_depth="advanced")
        for r in results.get("results", []):
            if len(sources) >= max_sources:
                break
            url = r["url"].split("#")[0].rstrip("/")
            if url in seen_urls:
                continue
            seen_urls.add(url)

            src = fetch_source(url)
            if src is None:
                print(f"  - skipped (no usable text): {url}")
                continue
            # near-duplicate check: same text under a different URL
            digest = hashlib.sha256(src.content[:5000].encode()).hexdigest()
            if digest in seen_hashes:
                print(f"  - skipped (duplicate content): {url}")
                continue
            seen_hashes.add(digest)

            sources.append(src)
            print(f"  + {src.published_at or 'no-date'} | {src.source_type.value:13} | {src.title[:70]}")
    return sources


def save(sources: list[SourceRecord]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for s in sources:
        (RAW_DIR / f"{s.id}.json").write_text(s.model_dump_json(indent=2), encoding="utf-8")
    print(f"\nSaved {len(sources)} sources to {RAW_DIR}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect sources for a topic")
    parser.add_argument("-q", "--query", action="append",
                        help="search query (repeatable). Defaults to a RAG query set.")
    parser.add_argument("-u", "--url", action="append",
                        help="seed URL to fetch directly (repeatable), e.g. an arXiv abs page")
    parser.add_argument("--max-sources", type=int, default=10)
    args = parser.parse_args()

    sources = collect(args.query or DEFAULT_QUERIES, args.max_sources, args.url)
    save(sources)


if __name__ == "__main__":
    main()
