"""app/db/tables.py - relational + vector storage (SQLAlchemy 2.0 + pgvector).

Why two retrieval targets?
  * events: carry event_date / valid_from / valid_to  -> "what happened in 2022?"
  * chunks: carry published_at only                   -> "what was known by end of 2022?"
Date fields stay separate: published_at != event_date != valid time != retrieved_at.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, Computed, Date, DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBED_DIM = 384  # BAAI/bge-small-en-v1.5


class Base(DeclarativeBase):
    pass


class Source(Base):
    __tablename__ = "sources"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    url: Mapped[str] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text)
    publisher: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    published_at: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    source_type: Mapped[str] = mapped_column(String(32))
    content: Mapped[str] = mapped_column(Text)


class Event(Base):
    __tablename__ = "events"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    topic: Mapped[str] = mapped_column(Text)
    statement: Mapped[str] = mapped_column(Text)
    event_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    event_date_precision: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    valid_from: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    valid_to: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    evidence_kind: Mapped[str] = mapped_column(String(20))
    evidence_span: Mapped[str] = mapped_column(Text)
    evidence_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    embedding: Mapped[Optional[list[float]]] = mapped_column(Vector(EMBED_DIM), nullable=True)

    __table_args__ = (
        Index("ix_events_event_date", "event_date"),
        Index(
            "ix_events_embedding", "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String(48), primary_key=True)  # "<source_id>-<index>", stable
    source_id: Mapped[str] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    chunk_index: Mapped[int] = mapped_column(Integer)
    heading: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    body: Mapped[str] = mapped_column(Text)
    published_at: Mapped[Optional[date]] = mapped_column(Date, nullable=True)  # copied from source for fast filtering
    embedding: Mapped[Optional[list[float]]] = mapped_column(Vector(EMBED_DIM), nullable=True)
    tsv: Mapped[Optional[str]] = mapped_column(TSVECTOR, Computed("to_tsvector('english', body)", persisted=True))

    __table_args__ = (
        Index("ix_chunks_published_at", "published_at"),
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
        Index(
            "ix_chunks_embedding", "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )