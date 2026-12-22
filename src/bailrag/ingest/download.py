"""Download data from the public AWS bucket.

The bucket stores each year in two forms:
  metadata/parquet/year=YYYY/metadata.parquet        one small table per year
  data/pdf/year=YYYY/english/<path>_EN.pdf           one PDF per judgment

We fetch the metadata tables first (about 14 MB for all years), pick out
bail cases with filter.py, then download only those PDFs.

Run:  python -m bailrag.ingest.download metadata
      python -m bailrag.ingest.download pdfs
"""

import sys

from pathlib import Path

import requests

import pandas as pd

from bailrag.config import (
    BUCKET_URL, FIRST_YEAR, LAST_YEAR, METADATA_DIR, PDF_DIR, PROCESSED_DIR,
)


def metadata_url(year: int) -> str:
    return f"{BUCKET_URL}/metadata/parquet/year={year}/metadata.parquet"


def pdf_url(year: int, path: str) -> str:
    # `path` is the metadata column of the same name, e.g. "2015_3_243_286".
    return f"{BUCKET_URL}/data/pdf/year={year}/english/{path}_EN.pdf"


def download_file(url: str, dest: Path) -> bool:
    """Save `url` to `dest`. Returns True if downloaded, False if already there.

    The file is streamed to disk in 1 MB pieces, so even a big file never has
    to fit in memory. We write to a temporary name first and rename at the
    end, so a download cut off halfway never leaves a broken file that looks
    finished.
    """
    if dest.exists():
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()  # stop with an error on 404, 403, etc.
        with open(tmp, "wb") as f:
            for piece in response.iter_content(chunk_size=1024 * 1024):
                f.write(piece)

    tmp.replace(dest)
    return True


def download_metadata(first_year: int = FIRST_YEAR, last_year: int = LAST_YEAR) -> None:
    for year in range(first_year, last_year + 1):
        dest = METADATA_DIR / f"{year}.parquet"
        fetched = download_file(metadata_url(year), dest)
        status = "downloaded" if fetched else "already have it"
        print(f"{year}: {status}  ({dest.stat().st_size / 1e6:.1f} MB)")


def download_pdfs() -> None:
    """Download the PDF of every case listed in candidates.csv."""
    candidates = pd.read_csv(PROCESSED_DIR / "candidates.csv")
    total = len(candidates)
    failed = []

    for i, row in enumerate(candidates.itertuples(), start=1):
        dest = PDF_DIR / f"{row.path}.pdf"
        try:
            fetched = download_file(pdf_url(row.year, row.path), dest)
        except requests.RequestException as error:
            # One missing file shouldn't stop the other 300+, so note it and go on.
            failed.append(row.path)
            print(f"[{i}/{total}] FAILED {row.path}: {error}")
            continue
        if fetched:
            print(f"[{i}/{total}] {row.path}")

    print(f"Done. {total - len(failed)} PDFs in {PDF_DIR}, {len(failed)} failed.")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "metadata"
    if what == "metadata":
        download_metadata()
    elif what == "pdfs":
        download_pdfs()
    else:
        print("Usage: python -m bailrag.ingest.download [metadata|pdfs]")
