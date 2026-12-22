"""Turn the raw text of a judgment PDF into clean text.

What pymupdf gives us is the text of each page, line by line, exactly as
printed. A lot of it is not the judges' words. We remove four kinds of junk:

1. Running headers on every page: the page number, "SUPREME COURT REPORTS",
   the citation "[2010] 5 S.C.R.", and (in newer PDFs) the case name.
2. Margin letters. The printed law reports put letters A to H down the
   margin so lawyers can cite a spot on a page ("page 1158, letter B").
   In older scanned PDFs, OCR reads them as lone letters on their own line,
   or glued to the start of a line ("B it is clear that...").
3. Line breaks in the middle of sentences, because the PDF wraps lines at
   the page width. We join lines back into paragraphs, and start a new
   paragraph only where the judgment starts a numbered paragraph ("5. ...").
4. Editorial front matter: the headnote, cases cited, lawyers' names.
   These were written by the law reporter, not the judges. We split them
   off: the headnote is kept separately (useful as a summary), and only
   the judgment itself goes on to be chunked.

Known limits, on purpose, to keep this simple:
- A margin letter in the middle of a line ("enlarged D on bail") stays.
- OCR spelling mistakes in old PDFs ("a/legation") stay.
"""

import re
from collections import Counter

# ---------- 1. running headers ----------

PAGE_NUMBER_RE = re.compile(r"^\d{1,4}$")
REPORTS_RE = re.compile(r"^SUPREME COURT REPORTS", re.IGNORECASE)
# A line that starts with an SCR citation is either the running header
# ("[2010] 5 S.C.R.", "[2024] 3 S.C.R. 421 : 2024 INSC 202") or, in newer
# PDFs, a footnote ("[2021] 6 SCR 1176 : (2022) 14 SCC 516"). Both go.
SCR_CITATION_RE = re.compile(r"^\[\d{4}[\])]\s*\d+\s*(\(ADDL\.\)\s*)?S\.?\s?C\.?\s?R\b")


def find_repeated_headers(pages: list[list[str]]) -> set[str]:
    """Lines that appear near the top of several pages are running headers.

    Newer PDFs print the case name at the top of every page. We can't list
    every case name in advance, so we look for lines that repeat in the first
    four lines of at least two pages.
    """
    counts = Counter()
    for lines in pages[1:]:  # page 1 has the real title, not a header
        counts.update(set(lines[:4]))
    return {line for line, n in counts.items() if n >= 2}


def is_header(line: str, repeated: set[str]) -> bool:
    return (
        bool(PAGE_NUMBER_RE.match(line))
        or bool(REPORTS_RE.match(line))
        or bool(SCR_CITATION_RE.match(line))
        or line in repeated
    )


# ---------- 2. margin letters ----------

# A whole line that is only a margin letter. OCR sometimes reads C as "c",
# D as "0" or "o", and adds stray dots or slashes.
MARGIN_LINE_RE = re.compile(r"^[A-Hc0o/·.\s]{1,4}$")
# A margin letter glued to the start of a line: "B it is clear". We only
# strip B to H; "A" is too often a real word ("A person...").
MARGIN_PREFIX_RE = re.compile(r"^[B-H]\s+(?=[a-z0-9(\"'])")


def strip_margin(line: str) -> str:
    return MARGIN_PREFIX_RE.sub("", line)


# ---------- 3. joining lines into paragraphs ----------

# A numbered paragraph starts a line: "5. Having perused..." in older PDFs,
# or a line that is only "5." in newer ones (the text follows on the next line).
PARA_START_RE = re.compile(r"^\d{1,3}\.(\s|$)")


def join_lines(lines: list[str]) -> str:
    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        if PARA_START_RE.match(line) and current:
            paragraphs.append(" ".join(current))
            current = []
        current.append(line)
    if current:
        paragraphs.append(" ".join(current))
    # A word broken across lines with a hyphen: "respondent- accused" stays
    # hyphenated, which is usually right in legal text ("sub-section").
    paragraphs = [re.sub(r"(\w)- (\w)", r"\1-\2", p) for p in paragraphs]
    # Squash tabs and repeated spaces into single spaces.
    paragraphs = [" ".join(p.split()) for p in paragraphs]
    return "\n\n".join(paragraphs)


# ---------- 4. splitting front matter from the judgment ----------

# Older reports: "The Judgment of the Court was delivered by". There are
# variants ("Judgments ... were", "Order of the Court was passed by") and
# OCR typos ("w~s", "deiivered", "was.delivered"), so we match loosely:
# "of the Court", then w + 1-3 characters, then "de?vered" or "passed".
# Newer reports: a line that is only "Judgment" or "ORDER" (maybe spaced out).
BODY_START_RE = re.compile(
    r"of\s+the\s+Court\s+w\S{1,3}\W*(de\S{1,3}vered|passed)(\s+by)?"
    r"|^\s*(J\s*U\s*D\s*G\s*M\s*E\s*N\s*T|Judgment|O\s*R\s*D\s*E\s*R|Order)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


# Newer PDFs end with an editorial note; it isn't part of the judgment.
TRAILER_RE = re.compile(r"Headnotes prepared by:.*$", re.DOTALL)


def split_front_matter(text: str) -> tuple[str, str, bool]:
    """Return (front_matter, judgment_body, found_marker)."""
    text = TRAILER_RE.sub("", text)
    match = BODY_START_RE.search(text)
    if not match:
        return "", text, False
    return text[: match.start()], text[match.end():], True


# ---------- putting it together ----------


def clean_lines(pages: list[str]) -> list[str]:
    """Steps 1 and 2: drop headers and margin junk, page by page."""
    # Remove invisible control characters (newer PDFs put one after page numbers).
    pages = [re.sub(r"[\x00-\x08\x0b-\x1f]", "", page) for page in pages]
    split_pages = [[line.strip() for line in page.splitlines()] for page in pages]
    repeated = find_repeated_headers(split_pages)

    kept = []
    for lines in split_pages:
        for line in lines:
            if not line or is_header(line, repeated) or MARGIN_LINE_RE.match(line):
                continue
            kept.append(strip_margin(line))
    return kept


def clean_judgment(pages: list[str]) -> dict:
    """Clean one judgment, given the text of each page.

    Returns the headnote/front matter and the body as separate strings.
    """
    lines = clean_lines(pages)
    front, body, found = split_front_matter("\n".join(lines))
    return {
        "front_matter": " ".join(front.split()),
        "body": join_lines([l for l in body.splitlines() if l.strip()]),
        "body_marker_found": found,
    }


# ---------- running it over every bail case ----------


def main() -> None:
    import json

    import pandas as pd
    import pymupdf

    from bailrag.config import PDF_DIR, PROCESSED_DIR

    cases = pd.read_csv(PROCESSED_DIR / "bail_cases.csv")
    out = PROCESSED_DIR / "judgments.jsonl"
    no_marker = []

    # JSON Lines: one judgment per line. We write as we go, so only one
    # judgment is ever in memory at a time.
    with open(out, "w", encoding="utf-8") as f:
        for row in cases.itertuples():
            with pymupdf.open(PDF_DIR / f"{row.path}.pdf") as doc:
                pages = [page.get_text() for page in doc]
            cleaned = clean_judgment(pages)
            if not cleaned["body_marker_found"]:
                no_marker.append(row.path)
            f.write(json.dumps({"path": row.path, **cleaned}, ensure_ascii=False) + "\n")

    print(f"Cleaned {len(cases)} judgments -> {out}")
    print(f"No 'judgment starts here' marker found in {len(no_marker)}: {no_marker[:5]}")


if __name__ == "__main__":
    main()
