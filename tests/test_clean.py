"""Tests for the cleaner, using small hand-made pages that copy the real
problems we saw in the PDFs."""

from bailrag.ingest.clean import (
    clean_judgment,
    join_lines,
    split_front_matter,
    strip_margin,
)

# Two fake pages in the style of an older scanned report.
OLD_STYLE_PAGES = [
    "[2010) 5 S.C.R. 1156\n"
    "A\n"
    "RAM v. STATE\n"
    "Bail: Grant of bail - Held: set aside.\n"
    "The Judgment of the Court w~s delivered by\n"
    "KATJU, J. 1. Heard learned counsel.\n"
    "2. Leave granted in both the\n"
    "B\n"
    "petitions.\n",
    "1158\n"
    "SUPREME COURT REPORTS\n"
    "[2010] 5 S.C.R.\n"
    "C of the case the respondent-\n"
    "accused was granted bail.\n"
    "3. Appeal allowed.\n",
]


def test_headers_and_margin_letters_are_removed():
    body = clean_judgment(OLD_STYLE_PAGES)["body"]
    assert "S.C.R." not in body
    assert "SUPREME COURT REPORTS" not in body
    assert "1158" not in body
    assert "\nB\n" not in body


def test_front_matter_is_split_off():
    result = clean_judgment(OLD_STYLE_PAGES)
    assert result["body_marker_found"]
    assert "Grant of bail - Held" in result["front_matter"]
    assert "Grant of bail - Held" not in result["body"]
    assert result["body"].startswith("KATJU, J.")


def test_numbered_paragraphs_become_separate_paragraphs():
    paragraphs = clean_judgment(OLD_STYLE_PAGES)["body"].split("\n\n")
    assert paragraphs[1].startswith("2. Leave granted in both the petitions.")
    assert paragraphs[2].startswith("3. Appeal allowed")


def test_lines_are_joined_across_page_breaks():
    body = clean_judgment(OLD_STYLE_PAGES)["body"]
    # The margin "C" is stripped and the hyphenated word is rejoined.
    assert "petitions. of the case the respondent-accused was granted bail." in body


def test_strip_margin_keeps_real_words():
    assert strip_margin("B it is clear") == "it is clear"
    assert strip_margin("A person was arrested") == "A person was arrested"
    assert strip_margin("Bail was granted") == "Bail was granted"


def test_new_style_paragraph_number_on_its_own_line():
    text = join_lines(["Judgment text starts.", "1.", "This appeal is", "dismissed.", "2.", "Heard."])
    assert text.split("\n\n") == [
        "Judgment text starts.",
        "1. This appeal is dismissed.",
        "2. Heard.",
    ]


def test_new_style_marker_and_trailer():
    text = "Headnotes\nsummary here\nJudgment\n1. Body.\nHeadnotes prepared by: X\nResult"
    front, body, found = split_front_matter(text)
    assert found
    assert "summary here" in front
    assert body.strip() == "1. Body."


def test_no_marker_keeps_everything_as_body():
    front, body, found = split_front_matter("just some text")
    assert (front, body, found) == ("", "just some text", False)
