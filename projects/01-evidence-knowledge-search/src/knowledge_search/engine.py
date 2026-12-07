from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from knowledge_search.chunking import split_text


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)


@dataclass
class SearchHit:
    source: str
    chunk_index: int
    text: str
    score: float


class KnowledgeEngine:
    def __init__(self, db_path: str = "./knowledge.db", encoder: Encoder | None = None) -> None:
        self.db_path = db_path
        self.encoder = encoder or SentenceTransformerEncoder()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    UNIQUE(source, chunk_index)
                )
            """)

    def add_document(self, source: str, text: str) -> int:
        if not source.strip():
            raise ValueError("source must not be empty")
        chunks = split_text(text)
        if not chunks:
            raise ValueError("document text must not be empty")
        vectors = self.encoder.encode(chunks)
        if vectors.ndim != 2 or len(vectors) != len(chunks):
            raise ValueError("encoder returned an invalid embedding matrix")

        with self._connect() as connection:
            connection.execute("DELETE FROM chunks WHERE source = ?", (source,))
            connection.executemany(
                "INSERT INTO chunks(source, chunk_index, text, embedding) VALUES (?, ?, ?, ?)",
                [
                    (source, index, chunk, np.asarray(vector, dtype=np.float32).tobytes())
                    for index, (chunk, vector) in enumerate(zip(chunks, vectors))
                ],
            )
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")

        query_vector = np.asarray(self.encoder.encode([query])[0], dtype=np.float32)
        norm = float(np.linalg.norm(query_vector))
        if norm == 0:
            raise ValueError("query embedding has zero magnitude")
        query_vector /= norm

        with self._connect() as connection:
            rows = connection.execute(
                "SELECT source, chunk_index, text, embedding FROM chunks"
            ).fetchall()

        scored: list[SearchHit] = []
        for row in rows:
            vector = np.frombuffer(row["embedding"], dtype=np.float32)
            if vector.shape != query_vector.shape:
                continue
            vector_norm = float(np.linalg.norm(vector))
            if vector_norm == 0:
                continue
            score = float(np.dot(query_vector, vector / vector_norm))
            scored.append(SearchHit(row["source"], row["chunk_index"], row["text"], score))

        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:top_k]
