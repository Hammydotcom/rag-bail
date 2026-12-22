"""Tests for the URL builders. They don't touch the network."""

from bailrag.ingest.download import metadata_url, pdf_url


def test_metadata_url():
    assert metadata_url(2015).endswith("/metadata/parquet/year=2015/metadata.parquet")


def test_pdf_url():
    url = pdf_url(2015, "2015_3_243_286")
    assert url.endswith("/data/pdf/year=2015/english/2015_3_243_286_EN.pdf")
