"""
app/api/main.py

Serves the timeline data and the frontend.

Run from the project root:
    uv run uvicorn app.api.main:app --reload
Then open http://127.0.0.1:8000
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

DATA_DIR = Path("data/processed")
UI_FILE = Path("ui/index.html")

app = FastAPI(title="Internet Time Machine", version="0.1.0")


def _read_json(name: str) -> list[dict]:
    path = DATA_DIR / name
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"{path} not found. Run the collect and extractor steps first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/timeline")
def timeline() -> dict:
    """Everything the frontend needs: verified events plus their sources."""
    return {"events": _read_json("events.json"), "sources": _read_json("sources.json")}


@app.get("/")
def index() -> FileResponse:
    if not UI_FILE.exists():
        raise HTTPException(status_code=404, detail="ui/index.html not found")
    return FileResponse(UI_FILE)