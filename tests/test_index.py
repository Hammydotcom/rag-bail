"""Tests for the full embedding run, with a fake model that counts its work."""

import pytest

from bailrag.retrieve import index, store


def make_chunk(number: int, text: str) -> dict:
    return {
        "chunk_id": f"case1_para_{number:03d}",
        "doc_id": "case1",
        "case_name": "Ram v. State",
        "date": "2020-01-01",
        "citation": "[2020] 1 S.C.R. 1",
        "neutral_citation": None,
        "bench": ["A Judge"],
        "para_start": number,
        "para_end": number,
        "text": text,
    }


class FakeEmbedder:
    def __init__(self):
        self.seen = []

    def passages(self, texts):
        self.seen += texts
        return [[1.0, float(len(t))] for t in texts]


@pytest.fixture
def collection(tmp_path):
    return store.get_collection(store.open_client(tmp_path), "para")


def test_everything_is_stored_across_batches(collection):
    chunks = [make_chunk(i, f"text {i}") for i in range(index.SAVE_EVERY + 5)]
    assert index.sync(collection, chunks, FakeEmbedder()) == len(chunks)
    assert collection.count() == len(chunks)


def test_second_run_skips_what_is_stored(collection):
    first, second = make_chunk(1, "one"), make_chunk(2, "two")
    index.sync(collection, [first], FakeEmbedder())
    embedder = FakeEmbedder()
    index.sync(collection, [first, second], embedder)
    assert embedder.seen == ["two"]


def test_changed_and_removed_chunks_are_updated(collection):
    index.sync(collection, [make_chunk(1, "old"), make_chunk(2, "gone")], FakeEmbedder())
    index.sync(collection, [make_chunk(1, "new")], FakeEmbedder())
    assert collection.get()["documents"] == ["new"]


def test_repeated_ids_stop_the_run():
    with pytest.raises(SystemExit, match="case1"):
        index.check_ids_are_unique([make_chunk(1, "a"), make_chunk(1, "a")])
    index.check_ids_are_unique([make_chunk(1, "a"), make_chunk(2, "a")])
