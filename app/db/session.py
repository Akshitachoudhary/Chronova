"""app/db/session.py - engine and table creation."""
from __future__ import annotations

import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

from app.db.tables import Base

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://itm:itm@localhost:5432/itm")
engine = create_engine(DATABASE_URL, pool_pre_ping=True)


def init_db() -> None:
    """Enable pgvector and create tables/indexes if missing (idempotent).
    Milestone 4: replace create_all with Alembic migrations."""
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)