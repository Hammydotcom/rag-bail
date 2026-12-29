"""Tests for hand marking: what lands on the page and how marks are counted."""

from bailrag.retrieve import marking as m

QUESTIONS = [{"question": "Q?", "quotes": ["the known answer"]}]


def hit(text: str) -> dict:
    return {"text": text, "case_name": "Ram v. State", "year": 2020, "chunk_id": "x_fixed_001"}


RESULTS = {
    "fixed": [[hit("has the known answer"), hit("shared"), hit("only in fixed")]],
    "para": [[hit("shared"), hit("only in para"), hit("other")]],
}


def test_page_skips_known_answers_and_repeats():
    texts = [r["text"] for r in m.rows_to_mark(QUESTIONS, RESULTS)]
    assert sorted(texts) == ["only in fixed", "only in para", "other", "shared"]


def test_page_does_not_reveal_the_chunker():
    for row in m.rows_to_mark(QUESTIONS, RESULTS):
        assert set(row) == {"id", "number", "question", "case", "text"}


def test_marks_count_for_both_chunkers():
    marks = {m.mark_id("Q?", "shared"): "yes", m.mark_id("Q?", "only in para"): "no"}
    verdicts = m.judge(QUESTIONS, RESULTS, marks)
    assert verdicts["fixed"] == [[True, True, None]]
    assert verdicts["para"] == [[True, False, None]]


def test_rewording_a_question_drops_its_old_marks():
    assert m.mark_id("Q?", "text") != m.mark_id("Q reworded?", "text")


def test_template_has_one_place_for_the_rows():
    assert m.TEMPLATE_FILE.read_text(encoding="utf-8").count("__ROWS__") == 1
