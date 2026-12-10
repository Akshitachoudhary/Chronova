"""
app/db/index_data.py

Loads data/raw/*.json (sources) and data/processed/events.json into PostgreSQL,
chunks the sources, and stores embeddings. Safe to run repeatedly (idempotent):
sources/events are merged by primary key, chunks are replaced per source.

Run from the project root:
    uv run python -m app.db.index_data
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db.session import engine, init_db
from app.db.tables import Chunk, Event, Source
from app.retrieval.chunking import chunk_source, contextual_text
from app.retrieval.embeddings import embed_texts

RAW_DIR = Path("data/raw")
EVENTS_FILE = Path("data/processed/events.json")


def _d(value: Optional[str]) -> Optional[date]:
    return date.fromisoformat(value[:10]) if value else None


def main() -> None:
    init_db()
    sources = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RAW_DIR.glob("*.json"))]
    if not sources:
        raise SystemExit("No sources in data/raw/. Run the collect step first.")
    events = json.loads(EVENTS_FILE.read_text(encoding="utf-8")) if EVENTS_FILE.exists() else []

    with Session(engine) as session, session.begin():
        for s in sources:
            session.merge(Source(
                id=s["id"], url=s["url"], title=s["title"], publisher=s.get("publisher"),
                published_at=_d(s.get("published_at")),
                retrieved_at=datetime.fromisoformat(s["retrieved_at"]),
                source_type=s["source_type"], content=s["content"],
            ))
        session.flush()

        n_chunks = 0
        for s in sources:
            session.execute(delete(Chunk).where(Chunk.source_id == s["id"]))
            chunks = chunk_source(s["content"])
            vectors = embed_texts([contextual_text(s["title"], c) for c in chunks])
            session.add_all([
                Chunk(
                    id=f"{s['id']}-{c.index:04d}", source_id=s["id"], chunk_index=c.index,
                    heading=c.heading, body=c.text, published_at=_d(s.get("published_at")),
                    embedding=v,
                )
                for c, v in zip(chunks, vectors)
            ])
            n_chunks += len(chunks)
            print(f"  {len(chunks):3} chunks  {s['title'][:70]}")

        known = {s["id"] for s in sources}
        usable = [e for e in events if e["source_id"] in known]
        vectors = embed_texts([f"{e['topic']}: {e['statement']}" for e in usable])
        for e, v in zip(usable, vectors):
            session.merge(Event(
                id=e["id"], source_id=e["source_id"], topic=e["topic"], statement=e["statement"],
                event_date=_d(e.get("event_date")), event_date_precision=e.get("event_date_precision"),
                valid_from=_d(e.get("valid_from")), valid_to=_d(e.get("valid_to")),
                evidence_kind=e["evidence_kind"], evidence_span=e["evidence_span"],
                evidence_verified=e.get("evidence_verified", False), embedding=v,
            ))
        skipped = len(events) - len(usable)

    with Session(engine) as session:
        for model in (Source, Event, Chunk):
            print(f"{model.__tablename__:8} rows: {session.scalar(select(func.count()).select_from(model))}")
    if skipped:
        print(f"Note: {skipped} events skipped because their source is not in data/raw/ (re-run the extractor).")


if __name__ == "__main__":
    main()