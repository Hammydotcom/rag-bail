"""Tests for the scoring used to compare the chunkers."""

import json

import pytest

from bailrag.retrieve import evaluate as ev


def test_quote_matches_despite_pdf_noise():
    texts = ["nothing here", "serious economic o\ufb00 ences,\nas held"]
    assert ev.first_correct_rank(texts, ["Economic offences as held"]) == 2


def test_no_match_gives_none():
    assert ev.first_correct_rank(["one", "two"], ["three"]) is None


def test_any_of_several_quotes_counts():
    assert ev.first_correct_rank(["the second quote"], ["first", "second quote"]) == 1


def test_scores():
    ranks = [1, 2, None, 4]
    assert ev.hit_at(ranks, 1) == 0.25
    assert ev.hit_at(ranks, 3) == 0.5
    assert ev.mrr(ranks) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)


def test_head_to_head_counts_a_miss_as_worst():
    assert ev.head_to_head([1, None, 3, None], [2, 10, 3, None]) == (1, 1, 2)


def test_question_file_is_well_formed():
    items = json.loads(ev.QUESTIONS_FILE.read_text(encoding="utf-8"))
    assert len({i["question"] for i in items}) == len(items)
    assert all(i["question"].strip() and i["quotes"] and all(i["quotes"]) for i in items)
