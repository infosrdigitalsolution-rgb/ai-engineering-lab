import numpy as np
import pytest

from knowledge_search.chunking import split_text
from knowledge_search.engine import KnowledgeEngine


class FakeEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            value = text.lower()
            if "cat" in value or "feline" in value:
                vectors.append([1.0, 0.0, 0.0])
            elif "car" in value or "vehicle" in value:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


def test_chunking_respects_overlap() -> None:
    assert split_text("abcdefghij", chunk_size=6, overlap=2) == ["abcdef", "efghij"]


def test_chunking_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        split_text("hello", chunk_size=5, overlap=5)


def test_empty_text_returns_no_chunks() -> None:
    assert split_text("   ") == []


def test_search_ranks_relevant_source_first(tmp_path) -> None:
    engine = KnowledgeEngine(str(tmp_path / "test.db"), encoder=FakeEncoder())
    engine.add_document("animals.txt", "A cat is a small feline.")
    engine.add_document("transport.txt", "A car is a road vehicle.")
    results = engine.search("feline", top_k=2)
    assert results[0].source == "animals.txt"
    assert results[0].score == pytest.approx(1.0)
    assert len(results) == 2


def test_reingesting_source_replaces_old_chunks(tmp_path) -> None:
    engine = KnowledgeEngine(str(tmp_path / "test.db"), encoder=FakeEncoder())
    engine.add_document("notes.txt", "A cat is here.")
    engine.add_document("notes.txt", "A car is here.")
    results = engine.search("car", top_k=5)
    assert len(results) == 1
    assert "car" in results[0].text
