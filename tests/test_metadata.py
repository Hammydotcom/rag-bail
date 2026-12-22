"""Tests for metadata tidying."""

from bailrag.ingest.metadata import iso_date, missing_fields, parse_bench, tidy_case_name


def test_tidy_case_name():
    assert tidy_case_name("RAM SINGH versus STATE OF  HARYANA") == "Ram Singh v. State Of Haryana"


def test_iso_date():
    assert iso_date("17-02-2025") == "2025-02-17"


def test_parse_bench_finds_author():
    bench, author = parse_bench("J.B. PARDIWALA*, R MAHADEVAN")
    assert bench == ["J.B. Pardiwala", "R Mahadevan"]
    assert author == "J.B. Pardiwala"


def test_parse_bench_without_author():
    bench, author = parse_bench("MARKANDEY KATJU, A.K. PATNAIK")
    assert bench == ["Markandey Katju", "A.K. Patnaik"]
    assert author is None


def test_missing_fields():
    doc = {"doc_id": "x", "case_name": "A v. B", "date": "2020-01-01", "citation": "", "bench": []}
    assert missing_fields(doc) == ["citation", "bench"]
