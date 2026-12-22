"""Dump the raw text of one judgment PDF to a .txt file, to look at.

Before writing a cleaner, look at what we're cleaning. This writes the text
exactly as pymupdf extracts it, with a marker at each page break.

Run:  python -m bailrag.ingest.peek 2010_5_1156_1160
Output: data/processed/peek/2010_5_1156_1160.txt  (open it in Notepad)
"""

import sys

import pymupdf

from bailrag.config import PDF_DIR, PROCESSED_DIR


def main(path: str) -> None:
    out_dir = PROCESSED_DIR / "peek"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{path}.txt"

    with pymupdf.open(PDF_DIR / f"{path}.pdf") as doc:
        pages = [page.get_text() for page in doc]

    with open(out, "w", encoding="utf-8") as f:
        for number, text in enumerate(pages, start=1):
            f.write(f"\n========== PAGE {number} ==========\n")
            f.write(text)

    print(f"{len(pages)} pages -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
