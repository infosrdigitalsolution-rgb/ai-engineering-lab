# Project 01 — Evidence-Based Knowledge Search

A local-first semantic search API for personal or team knowledge. It turns text documents into overlapping chunks, embeds them, stores vectors and metadata in SQLite, and retrieves relevant passages with source references.

This is a retrieval system, not a chatbot: it returns evidence rather than inventing an answer. A generation layer can be added later while preserving citations.

## Why it matters

Many AI applications fail because they retrieve weak context or cannot show where an answer came from. This project demonstrates the retrieval foundation used by document assistants, support copilots, and retrieval-augmented generation (RAG) systems.

## Architecture

```text
POST /documents -> chunker -> embedding model -> SQLite
POST /search    -> query embedding -> cosine ranking -> passages + sources
```

- **Chunking:** deterministic character windows with configurable overlap.
- **Embeddings:** Sentence Transformers, normalized for cosine similarity.
- **Storage:** SQLite stores source metadata, chunk text, and vector bytes.
- **Retrieval:** cosine similarity ranks passages and returns source IDs and chunk positions.
- **API:** FastAPI with request validation and a health endpoint.

## Quick start

Python 3.10 or newer:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
uvicorn knowledge_search.api:app --reload
```

The embedding model downloads on first use. Default: `sentence-transformers/all-MiniLM-L6-v2`.

## API

- `GET /health`
- `POST /documents`: `{"source":"handbook.txt","text":"Your document text..." }`
- `POST /search`: `{"query":"Where is the information?","top_k":5}`

Results include source, chunk index, passage text, and similarity score.

## Configuration

- `KNOWLEDGE_DB_PATH`: SQLite path (default `./knowledge.db`)
- `EMBEDDING_MODEL`: Sentence Transformers model name

## Tests

```bash
pytest
```

Tests use a deterministic fake embedder, so they do not download a model or require network access.

## Limitations and next steps

- First model load requires a model download.
- This version accepts plain text; PDF/Office ingestion is a separate milestone.
- Similarity scores are ranking signals, not calibrated probabilities.
- Production hardening should add authentication, rate limiting, document deletion, tenant isolation, and a managed vector index for larger collections.
- A future RAG layer should cite retrieved chunk IDs and refuse unsupported claims.

## License

MIT
