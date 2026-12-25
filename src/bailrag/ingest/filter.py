"""Pick out likely bail cases using only the metadata tables.

The `description` column is almost always empty, but `raw_html` (the HTML of
the court website's search result) contains a short headnote: a summary of
the legal issue. We pull that text out and search it for bail keywords.

This is a first, cheap pass. It decides which PDFs are worth downloading.
Later we can check the full judgment text to confirm.

Run:  python -m bailrag.ingest.filter
Output: data/processed/candidates.csv
"""

import html
import re

import pandas as pd

from bailrag.config import FIRST_YEAR, LAST_YEAR, METADATA_DIR, PROCESSED_DIR

# The headnote sits between the judges' line ("Coram : ...</strong><br>")
# and the case details line ("<strong class='caseDetailsTD'").
HEADNOTE_RE = re.compile(r"Coram\s*:.*?</strong><br>(.*?)<br><strong class='caseDetailsTD'", re.S)
CORAM_RE = re.compile(r"Coram\s*:(.*?)</strong>", re.S)
TAG_RE = re.compile(r"<[^>]+>")

# Words that mark a bail case. \b means "word boundary", so "bail" matches
# "bail" and "Bail" (we ignore case) but not "bailiff".
BAIL_RE = re.compile(r"\bbail\b", re.IGNORECASE)

# "Default bail" under s.167(2) CrPC: if police don't finish the
# investigation in 60/90 days, the accused gets a right to bail. Headnotes
# often only cite the section. Found by the recall check (Rathin Dandapat).
DEFAULT_BAIL_RE = re.compile(r"167\s*\(\s*2\s*\)")


def html_to_text(fragment: str) -> str:
    """Strip HTML tags, turn &middot; and friends into characters, tidy spaces."""
    text = TAG_RE.sub(" ", fragment)
    text = html.unescape(text)
    return " ".join(text.split())


def extract_headnote(raw_html: str | None) -> str:
    match = HEADNOTE_RE.search(raw_html or "")
    return html_to_text(match.group(1)) if match else ""


def extract_coram(raw_html: str | None) -> str:
    """The bench, e.g. 'DIPAK MISRA*, V. GOPALA GOWDA' (* marks the author)."""
    match = CORAM_RE.search(raw_html or "")
    if not match:
        return ""
    # The author's star is inside a <sup> tag; keep it as a plain '*'.
    text = re.sub(r"<sup[^>]*>\*</sup>", "*", match.group(1))
    return html_to_text(text)


def is_bail_case(title: str, headnote: str) -> bool:
    text = f"{title} {headnote}"
    return bool(BAIL_RE.search(text) or DEFAULT_BAIL_RE.search(text))


def load_all_metadata() -> pd.DataFrame:
    tables = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        tables.append(pd.read_parquet(METADATA_DIR / f"{year}.parquet"))
        # A judgment can be listed in two yearly tables, so keep each one once.
    combined = pd.concat(tables, ignore_index=True)
    return combined.drop_duplicates(subset="path")


def build_candidates() -> pd.DataFrame:
    df = load_all_metadata()
    df["headnote"] = df["raw_html"].map(extract_headnote)
    df["coram"] = df["raw_html"].map(extract_coram)
    df["is_bail"] = [is_bail_case(t or "", h) for t, h in zip(df["title"], df["headnote"])]

    keep = ["year", "path", "title", "citation", "case_id", "cnr",
            "decision_date", "coram", "disposal_nature", "headnote"]
    candidates = df.loc[df["is_bail"], keep]

    print(f"Judgments checked: {len(df)}")
    print(f"Empty headnotes:   {(df['headnote'] == '').sum()}")
    print(f"Bail candidates:   {len(candidates)}")
    print(candidates.groupby("year").size().to_string())
    return candidates


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "candidates.csv"
    build_candidates().to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
