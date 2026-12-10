"""
app/retrieval/baseline.py

BASELINE retrieval: plain vector search over chunks, no time awareness.
This is the "ordinary RAG" you will beat (and honestly compare against) in the benchmark.

Try it:
    uv run python -m app.retrieval.baseline "When was RAG introduced?" -k 5
"""
from __future__ import annotations

import argparse

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.session import engine
from app.db.tables import Chunk, Source
from app.retrieval.embeddings import embed_query


def vector_search_chunks(session: Session, query: str, k: int = 5):
    qv = embed_query(query)
    distance = Chunk.embedding.cosine_distance(qv)
    stmt = (
        select(Chunk, Source.title, distance.label("distance"))
        .join(Source, Source.id == Chunk.source_id)
        .order_by(distance)
        .limit(k)
    )
    return session.execute(stmt).all()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    with Session(engine) as session:
        for chunk, title, dist in vector_search_chunks(session, args.query, args.k):
            print(f"\n[{dist:.3f}] {title[:60]} | published {chunk.published_at or 'unknown'} | {chunk.heading or '-'}")
            print("   " + chunk.body[:220].replace("\n", " "))


if __name__ == "__main__":
    main()