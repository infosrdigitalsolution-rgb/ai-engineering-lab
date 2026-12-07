from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from knowledge_search.engine import KnowledgeEngine

app = FastAPI(
    title="Evidence-Based Knowledge Search",
    description="Local-first semantic retrieval that returns source-backed passages.",
    version="0.1.0",
)


@lru_cache
def get_engine() -> KnowledgeEngine:
    return KnowledgeEngine(os.getenv("KNOWLEDGE_DB_PATH", "./knowledge.db"))


class DocumentInput(BaseModel):
    source: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=200_000)


class SearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=5, ge=1, le=20)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "evidence-knowledge-search"}


@app.post("/documents")
def add_document(payload: DocumentInput) -> dict[str, int | str]:
    try:
        count = get_engine().add_document(payload.source, payload.text)
        return {"status": "indexed", "source": payload.source, "chunks": count}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/search")
def search(payload: SearchInput) -> dict[str, list[dict[str, str | int | float]]]:
    try:
        hits = get_engine().search(payload.query, payload.top_k)
        return {
            "results": [
                {
                    "source": hit.source,
                    "chunk_index": hit.chunk_index,
                    "text": hit.text,
                    "score": round(hit.score, 4),
                }
                for hit in hits
            ]
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
