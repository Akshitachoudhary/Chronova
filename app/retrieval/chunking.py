"""
app/retrieval/chunking.py

Structure-aware chunking: never split a paragraph unless it is huge, group paragraphs
under the nearest heading, and keep the heading with every chunk.

trafilatura's plain text has no markup, so headings are detected heuristically:
a short line without sentence punctuation that is followed by a longer line.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

TARGET_CHARS = 1200   # ~300 tokens: close a chunk once it reaches this size
MAX_CHARS = 1800      # a single paragraph longer than this is split at sentence boundaries
HEADING_MAX = 90


@dataclass
class TextChunk:
    index: int
    heading: Optional[str]
    text: str


def looks_like_heading(line: str, next_line: Optional[str]) -> bool:
    s = line.strip()
    if not (3 <= len(s) <= HEADING_MAX) or s[-1] in ".?!:;,)":
        return False
    return next_line is None or len(next_line.strip()) > len(s)


def split_long(paragraph: str, max_chars: int = MAX_CHARS) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_source(content: str) -> list[TextChunk]:
    lines = [ln for ln in content.split("\n") if ln.strip()]
    chunks: list[TextChunk] = []
    buffer: list[str] = []
    heading: Optional[str] = None

    def flush() -> None:
        if buffer:
            chunks.append(TextChunk(len(chunks), heading, "\n".join(buffer)))
            buffer.clear()

    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if looks_like_heading(line, nxt):
            flush()
            heading = line.strip()
            continue
        for piece in split_long(line.strip()):
            if buffer and sum(len(b) for b in buffer) + len(piece) > TARGET_CHARS:
                flush()
            buffer.append(piece)
    flush()
    return chunks


def contextual_text(title: str, chunk: TextChunk) -> str:
    """Text that gets embedded: title and heading give the chunk its context."""
    head = f"{title} - {chunk.heading}" if chunk.heading else title
    return f"{head}\n{chunk.text}"
    