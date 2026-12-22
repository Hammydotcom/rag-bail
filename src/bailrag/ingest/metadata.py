"""Attach clean metadata to every cleaned judgment.

Every chunk we make later must say which case it came from: case name,
date, citation and bench. We could try to read these out of the PDF text,
but the court's own metadata table already has them, typed in by people
rather than OCR'd, so we take them from there and only tidy the format.

Inputs:  data/processed/bail_cases.csv   (metadata, from filter + confirm)
         data/processed/judgments.jsonl  (clean text, from clean.py)
Output:  data/processed/documents.jsonl  (one judgment per line: metadata + text)

Run:  python -m bailrag.ingest.metadata
"""

import json
from datetime import datetime

import pandas as pd

from bailrag.config import PROCESSED_DIR

REQUIRED = ["doc_id", "case_name", "date", "citation", "bench"]


def tidy_case_name(title: str) -> str:
    """'RAM SINGH versus STATE OF U.P.' -> 'Ram Singh v. State Of U.P.'

    Indian law reports write case names as "X v. Y". Title case is easier
    to read than all-capitals. Python's .title() gets a few things wrong
    ("U.P." stays fine, "Ors." becomes "Ors."), which is acceptable here.
    """
    name = " ".join(title.split())  # also squashes double spaces
    name = name.replace(" versus ", " v. ")
    return name.title().replace(" V. ", " v. ")


def iso_date(ddmmyyyy: str) -> str:
    """'17-02-2025' -> '2025-02-17'. ISO dates sort correctly as text."""
    return datetime.strptime(ddmmyyyy, "%d-%m-%Y").date().isoformat()


def parse_bench(coram: str) -> tuple[list[str], str | None]:
    """'J.B. PARDIWALA*, R MAHADEVAN' -> (['J.B. Pardiwala', 'R Mahadevan'], 'J.B. Pardiwala')

    The star marks the judge who wrote the judgment.
    """
    judges, author = [], None
    for part in coram.split(","):
        name = part.strip()
        if not name:
            continue
        is_author = name.endswith("*")
        name = name.rstrip("*").strip().title()
        judges.append(name)
        if is_author:
            author = name
    return judges, author


def build_document(meta: dict, cleaned: dict) -> dict:
    bench, author = parse_bench(meta["coram"])
    return {
        "doc_id": meta["path"],
        "case_name": tidy_case_name(meta["title"]),
        "date": iso_date(meta["decision_date"]),
        "citation": meta["citation"],
        "neutral_citation": meta["case_id"] if isinstance(meta["case_id"], str) else None,
        "bench": bench,
        "author": author,
        "headnote": cleaned["front_matter"],
        "body": cleaned["body"],
    }


def missing_fields(doc: dict) -> list[str]:
    return [field for field in REQUIRED if not doc.get(field)]


def main() -> None:
    meta_by_path = {row["path"]: row for row in pd.read_csv(PROCESSED_DIR / "bail_cases.csv").to_dict("records")}
    out = PROCESSED_DIR / "documents.jsonl"
    problems = []
    count = 0

    with open(PROCESSED_DIR / "judgments.jsonl", encoding="utf-8") as src, \
         open(out, "w", encoding="utf-8") as dst:
        for line in src:
            cleaned = json.loads(line)
            doc = build_document(meta_by_path[cleaned["path"]], cleaned)
            if missing := missing_fields(doc):
                problems.append((doc["doc_id"], missing))
            dst.write(json.dumps(doc, ensure_ascii=False) + "\n")
            count += 1

    print(f"Wrote {count} documents -> {out}")
    if problems:
        print(f"{len(problems)} documents are missing required fields:")
        for doc_id, missing in problems:
            print(f"  {doc_id}: {missing}")
    else:
        print(f"All documents have: {', '.join(REQUIRED)}")


if __name__ == "__main__":
    main()
