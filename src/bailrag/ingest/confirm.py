"""Second pass: use the full judgment text to drop passing mentions.

The headnote filter catches cases that *mention* bail, including murder
appeals that end with "the appellant's bail bonds stand discharged". A
judgment that is really about bail talks about it a lot, so we count how
many times "bail" appears in the full PDF text.

We keep cases with at least MIN_BAIL_MENTIONS mentions. Why 3, not more:
short bail orders (2-4 pages) can mention bail only 5-8 times, so a high
cut-off throws real cases away. 3 still drops the clear passing mentions
(a custody dispute, a job appointment, "bail bonds stand discharged").
We'd rather keep a little junk than lose a real case: junk tends to rank
low in retrieval, but a missing case can never be found.

Run:  python -m bailrag.ingest.confirm
Output: data/processed/candidates_counted.csv  (every candidate + counts)
        data/processed/bail_cases.csv          (the final list)
"""

import re

import pandas as pd
import pymupdf

from bailrag.config import PDF_DIR, PROCESSED_DIR

BAIL_RE = re.compile(r"\bbail\b", re.IGNORECASE)
MIN_BAIL_MENTIONS = 3


def count_bail(text: str) -> int:
    return len(BAIL_RE.findall(text))


def keep_case(bail_count) -> bool:
    # A missing PDF gives no count (NaN); NaN >= 3 is False, so it is dropped.
    return bail_count >= MIN_BAIL_MENTIONS


def main() -> None:
    candidates = pd.read_csv(PROCESSED_DIR / "candidates.csv")

    counts, pages = [], []
    for row in candidates.itertuples():
        pdf = PDF_DIR / f"{row.path}.pdf"
        if not pdf.exists():
            counts.append(None)
            pages.append(None)
            continue
        with pymupdf.open(pdf) as doc:
            pages.append(len(doc))
            text = "\n".join(page.get_text() for page in doc)
        counts.append(count_bail(text))

    candidates["bail_count"] = counts
    candidates["pages"] = pages
    out = PROCESSED_DIR / "candidates_counted.csv"
    candidates.to_csv(out, index=False)

    # How many cases have 1 mention, 2 mentions, ... (capped at 10+).
    bins = candidates["bail_count"].clip(upper=10)
    print("bail mentions -> number of cases  (10 means 10 or more)")
    print(bins.value_counts().sort_index().to_string())
    print(f"Missing PDFs: {candidates['bail_count'].isna().sum()}")
    print(f"Saved {out}")

    final = candidates[candidates["bail_count"].map(keep_case)]
    final_out = PROCESSED_DIR / "bail_cases.csv"
    final.to_csv(final_out, index=False)
    print(f"Kept {len(final)} of {len(candidates)} (at least {MIN_BAIL_MENTIONS} mentions)")
    print(f"Saved {final_out}")


if __name__ == "__main__":
    main()
