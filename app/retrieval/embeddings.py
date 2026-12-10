"""app/retrieval/embeddings.py - local embeddings with fastembed (ONNX, no GPU, no API key)."""
from __future__ import annotations

from functools import lru_cache

from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"   # 384 dimensions; must match EMBED_DIM in app/db/tables.py


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    return TextEmbedding(model_name=MODEL_NAME)   # downloads ~130 MB the first time


def embed_texts(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _model().passage_embed(texts)]


def embed_query(query: str) -> list[float]:
    # bge models use a different (instruction) prefix for queries than for passages
    return next(iter(_model().query_embed(query))).tolist()