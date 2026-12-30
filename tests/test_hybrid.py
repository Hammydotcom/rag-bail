"""Tests for keyword search and for joining it with vector search."""

import pytest

from bailrag.retrieve import store
from bailrag.retrieve.hybrid import Searcher, fuse
from bailrag.retrieve.keyword import KeywordIndex

TEXTS = [
    "bail was granted by the court",
    "bail on condition of tying a rakhi",
    "the court cancelled bail bail bail",
]


def test_rare_word_beats_a_repeated_common_word():
    assert KeywordIndex(TEXTS).search("rakhi bail", k=3)[0] == 1


def test_case_and_punctuation_do_not_matter():
    assert KeywordIndex(TEXTS).search("RAKHI?", k=3) == [1]


def test_no_shared_words_gives_no_results():
    assert KeywordIndex(TEXTS).search("murder of the", k=3) == []


def test_shorter_chunk_wins_when_all_else_is_equal():
    index = KeywordIndex(["surety " + "other " * 50, "surety other"])
    assert index.search("surety", k=2) == [1, 0]


def test_fuse_prefers_what_both_lists_like():
    assert fuse([["a", "both"], ["b", "both"]])[0] == "both"


def test_fuse_keeps_results_found_by_only_one_list():
    assert set(fuse([["a"], ["b", "c"]])) == {"a", "b", "c"}


class FakeEmbedder:
    def question(self, text):
        return [1.0, 0.0]


@pytest.fixture
def searcher(tmp_path):
    collection = store.get_collection(store.open_client(tmp_path), "test")
    chunks = [{
        "chunk_id": f"c{i}", "doc_id": "d", "case_name": "Ram v. State", "date": "2020-01-01",
        "citation": "X", "neutral_citation": None, "bench": ["A"], "para_start": 1, "para_end": 1,
        "text": text,
    } for i, text in enumerate(TEXTS)]
    store.add_chunks(collection, chunks, [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    return Searcher(FakeEmbedder(), collection)


def test_each_mode_uses_its_own_search(searcher):
    assert searcher.search("rakhi", k=1, mode="vector")[0]["chunk_id"] == "c0"
    assert searcher.search("rakhi", k=1, mode="keyword")[0]["chunk_id"] == "c1"


def test_hybrid_returns_full_chunks(searcher):
    hits = searcher.search("rakhi", k=3)
    assert hits[0]["chunk_id"] == "c1"
    assert hits[0]["case_name"] == "Ram v. State"


def test_unknown_mode_is_an_error(searcher):
    with pytest.raises(ValueError):
        searcher.search("rakhi", mode="magic")
