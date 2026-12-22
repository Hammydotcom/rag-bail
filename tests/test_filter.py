"""Tests for the metadata filter, using a small hand-made HTML sample."""

from bailrag.ingest.filter import extract_coram, extract_headnote, is_bail_case

SAMPLE_HTML = (
    "<strong>Coram : A. JUDGE<sup class=\"tooltip-sup\">*</sup>, B. JUDGE</strong><br>"
    " Code of Criminal Procedure, 1973 &middot; s.438 - Anticipatory bail - Grant of"
    "<br><strong class='caseDetailsTD' >Decision Date : 01-01-2020</strong>"
)


def test_extract_headnote():
    assert extract_headnote(SAMPLE_HTML) == (
        "Code of Criminal Procedure, 1973 · s.438 - Anticipatory bail - Grant of"
    )


def test_extract_headnote_handles_missing_html():
    assert extract_headnote(None) == ""


def test_extract_coram_keeps_author_star():
    assert extract_coram(SAMPLE_HTML) == "A. JUDGE*, B. JUDGE"


def test_is_bail_case():
    assert is_bail_case("", "Anticipatory bail - Grant of")
    assert is_bail_case("", "BAIL - cancellation")
    assert not is_bail_case("", "Appointment of bailiff")
    assert not is_bail_case("", "Land acquisition - compensation")


def test_is_bail_case_catches_default_bail_section():
    assert is_bail_case("", "Code of Criminal Procedure, 1973 - s.167(2) - Investigation not completed")
    assert is_bail_case("", "s. 167 (2) proviso")
