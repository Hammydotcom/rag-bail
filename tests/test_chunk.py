"""Tests for both chunkers, on a small made-up judgment."""

from bailrag.ingest.chunk import (
    chunk_fixed,
    chunk_paragraphs,
    numbered_paragraphs,
    windows,
)


def make_doc(body: str) -> dict:
    return {
        "doc_id": "2020_1_1_10",
        "case_name": "Ram v. State",
        "date": "2020-01-01",
        "citation": "[2020] 1 S.C.R. 1",
        "neutral_citation": "2020 INSC 1",
        "bench": ["A Judge", "B Judge"],
        "body": body,
    }


def para(number: int, n_words: int) -> str:
    """A paragraph like '3. w3 w3 w3 ...' with n_words words after the number."""
    return f"{number}. " + " ".join([f"w{number}"] * n_words)


# ---------- paragraph numbers ----------


def test_numbered_paragraphs_reads_numbers():
    body = "Leave granted.\n\n1. First.\n\n2. Second.\n\nA quoted bit without a number."
    assert [n for n, _ in numbered_paragraphs(body)] == [0, 1, 2, 2]


def test_numbered_paragraphs_handles_judge_name_first():
    body = "A.K. PATNAIK, J. 1. Heard counsel.\n\n2. Leave granted."
    assert [n for n, _ in numbered_paragraphs(body)] == [1, 2]


def test_quoted_paragraph_number_is_not_mistaken():
    body = '5. The Court said:\n\n"12. From these materials..."'
    assert [n for n, _ in numbered_paragraphs(body)] == [5, 5]


# ---------- chunker A ----------


def test_windows_overlap():
    assert windows(700, 300, 50) == [(0, 300), (250, 550), (500, 700)]
    assert windows(100, 300, 50) == [(0, 100)]


def test_fixed_chunks_have_size_and_overlap():
    doc = make_doc("\n\n".join(para(i, 99) for i in range(1, 8)))  # 7 x 100 words
    chunks = chunk_fixed(doc, size=300, overlap=50)
    assert [c["n_words"] for c in chunks] == [300, 300, 200]
    first, second = chunks[0]["text"].split(), chunks[1]["text"].split()
    assert first[-50:] == second[:50]


def test_fixed_chunks_know_their_paragraphs():
    doc = make_doc("\n\n".join(para(i, 99) for i in range(1, 8)))
    chunks = chunk_fixed(doc, size=300, overlap=50)
    assert (chunks[0]["para_start"], chunks[0]["para_end"]) == (1, 3)
    assert (chunks[1]["para_start"], chunks[1]["para_end"]) == (3, 6)


# ---------- chunker B ----------


def test_paragraph_chunks_never_split_a_normal_paragraph():
    doc = make_doc("\n\n".join(para(i, 99) for i in range(1, 8)))
    chunks = chunk_paragraphs(doc, max_words=300, min_words=100)
    for chunk in chunks:
        for piece in chunk["text"].split("\n\n"):
            assert len(piece.split()) == 100  # every paragraph arrives whole
    assert [(c["para_start"], c["para_end"]) for c in chunks] == [(1, 3), (4, 6), (7, 7)]


def test_long_paragraph_is_cut_and_keeps_its_number():
    doc = make_doc(para(1, 50) + "\n\n" + para(2, 699) + "\n\n" + para(3, 50))
    chunks = chunk_paragraphs(doc, max_words=300, min_words=100)
    middle = [c for c in chunks if c["para_start"] == 2]
    assert len(middle) == 3
    assert all(c["para_end"] == 2 for c in middle)


# ---------- both ----------


def test_every_chunk_carries_metadata():
    doc = make_doc("\n\n".join(para(i, 99) for i in range(1, 8)))
    for chunk in chunk_fixed(doc) + chunk_paragraphs(doc):
        for field in ["case_name", "date", "citation", "bench", "para_start", "para_end"]:
            assert chunk[field] not in (None, "", [])
        assert chunk["chunk_id"].startswith("2020_1_1_10_")


def test_empty_body_gives_no_chunks():
    assert chunk_fixed(make_doc("")) == []
    assert chunk_paragraphs(make_doc("")) == []
