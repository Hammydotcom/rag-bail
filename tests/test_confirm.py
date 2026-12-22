"""Tests for the full-text confirmation step."""

from bailrag.ingest.confirm import count_bail, keep_case


def test_count_bail_counts_whole_words_any_case():
    assert count_bail("Bail granted. The bail bond... BAIL") == 3
    assert count_bail("the bailiff arrived") == 0


def test_keep_case_threshold():
    assert keep_case(3)
    assert keep_case(40)
    assert not keep_case(2)
    assert not keep_case(float("nan"))  # missing PDF
