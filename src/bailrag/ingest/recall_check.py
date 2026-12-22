"""How many bail cases does the headnote filter miss?

The filter only sees the first ~550 characters of each headnote. A case
could be about bail and still not say "bail" that early. To find out how
often that happens, we take a random sample of the cases the filter
REJECTED, download their PDFs, and count "bail" in the full text.

We sample only criminal cases, because a land or tax case is very unlikely
to be about bail. Sampling where misses are likely makes a small sample
more informative.

Run:  python -m bailrag.ingest.recall_check
"""

import re

import pymupdf

from bailrag.config import RAW_DIR
from bailrag.ingest.download import download_file, pdf_url
from bailrag.ingest.filter import extract_headnote, is_bail_case, load_all_metadata

SAMPLE_SIZE = 40
SAMPLE_DIR = RAW_DIR / "recall_sample"

# Signs that a headnote is about criminal law.
CRIMINAL_RE = re.compile(
    r"Criminal Procedure|Cr\.?\s?P\.?\s?C|Penal Code|I\.?P\.?C|Narcotic|NDPS|"
    r"Prevention of Corruption|Unlawful Activities|Nagarik Suraksha",
    re.IGNORECASE,
)
BAIL_RE = re.compile(r"\bbail\b", re.IGNORECASE)


def pdf_text(path) -> str:
    with pymupdf.open(path) as doc:
        return "\n".join(page.get_text() for page in doc)


def first_mention(text: str, width: int = 120) -> str:
    """A short window of text around the first 'bail', to judge the context."""
    match = BAIL_RE.search(text)
    if not match:
        return ""
    start = max(0, match.start() - width)
    return " ".join(text[start : match.end() + width].split())


def main() -> None:
    df = load_all_metadata()
    df["headnote"] = df["raw_html"].map(extract_headnote)
    rejected = df[[not is_bail_case(t or "", h) for t, h in zip(df["title"], df["headnote"])]]
    criminal = rejected[rejected["headnote"].str.contains(CRIMINAL_RE)]
    print(f"Rejected by filter: {len(rejected)}, of which criminal: {len(criminal)}")

    # random_state fixes the "random" pick, so you get the same sample every run.
    sample = criminal.sample(n=SAMPLE_SIZE, random_state=42)

    for row in sample.itertuples():
        dest = SAMPLE_DIR / f"{row.path}.pdf"
        download_file(pdf_url(row.year, row.path), dest)
        text = pdf_text(dest)
        count = len(BAIL_RE.findall(text))
        print(f"\n{row.path} | {row.title[:70]}")
        print(f"  'bail' appears {count} times")
        if count:
            print(f"  first mention: ...{first_mention(text)}...")


if __name__ == "__main__":
    main()
