"""Tests for the vector store, using tiny made-up vectors (no model needed)."""

import pytest

from bailrag.retrieve import store
from bailrag.retrieve.trial import spread_sample


def make_chunk(number: int, date: str) -> dict:
    return {
        "chunk_id": f"case{number}_para_000",
        "doc_id": f"case{number}",
        "case_name": f"Case {number}",
        "date": date,
        "citation": "[2020] 1 S.C.R. 1",
        "neutral_citation": None,
        "bench": ["A Judge", "B Judge"],
        "para_start": 1,
        "para_end": 2,
        "text": f"text {number}",
    }


CHUNKS = [make_chunk(1, "2012-01-01"), make_chunk(2, "2021-01-01"), make_chunk(3, "2023-01-01")]
# Pretend vectors with 2 numbers: case 1 points right, case 3 up, case 2 in between.
VECTORS = [[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]]


@pytest.fixture
def collection(tmp_path):
    made = store.new_collection(store.open_client(tmp_path), "test")
    store.add_chunks(made, CHUNKS, VECTORS)
    return made


def test_closest_chunk_comes_first(collection):
    hits = store.search(collection, [1.0, 0.0], k=3)
    assert [h["doc_id"] for h in hits] == ["case1", "case2", "case3"]
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-4)
    assert hits[2]["score"] == pytest.approx(0.0, abs=1e-4)


def test_score_ignores_vector_length(collection):
    """Cosine looks at direction only, so a 10x longer vector scores the same."""
    assert store.search(collection, [10.0, 0.0], k=1)[0]["score"] == pytest.approx(1.0, abs=1e-4)


def test_filter_by_year(collection):
    hits = store.search(collection, [1.0, 0.0], k=3, where={"year": {"$gte": 2020}})
    assert [h["doc_id"] for h in hits] == ["case2", "case3"]


def test_result_keeps_text_and_citation(collection):
    hit = store.search(collection, [1.0, 0.0], k=1)[0]
    assert hit["text"] == "text 1"
    assert hit["bench"] == "A Judge, B Judge"
    assert (hit["para_start"], hit["para_end"]) == (1, 2)


def test_data_is_still_there_after_reopening(collection, tmp_path):
    reopened = store.open_client(tmp_path).get_collection("test", embedding_function=None)
    assert reopened.count() == 3


def test_new_collection_starts_empty(collection, tmp_path):
    assert store.new_collection(store.open_client(tmp_path), "test").count() == 0


def test_sample_is_spread_out():
    sample = spread_sample(list(range(1000)), 100)
    assert len(sample) == 100
    assert sample[:3] == [0, 10, 20]
    assert spread_sample([1, 2], 100) == [1, 2]
