"""Mark search results by hand, then compare the chunkers using those marks.

evaluate.py accepts only results that contain a known quote, so it misses
good answers from other judgments. Here a person reads the results instead.

Step 1, make the page:
    python -m bailrag.retrieve.marking make
It collects the top 3 results of BOTH chunkers for every question, mixes them
up, and writes eval/marking.html. The page doesn't say which chunker found
what, so a favourite can't influence the marks ("blind" marking). Results that
contain a known quote are already counted as correct, so they are left out.

Step 2, open eval/marking.html in a browser, mark, and save the marks file
into the eval folder.

Step 3, score:
    python -m bailrag.retrieve.marking score eval/marks.json
"""

import hashlib
import json
import random
import sys
from pathlib import Path

from bailrag.config import ROOT
from bailrag.retrieve import store
from bailrag.retrieve.embed import Embedder
from bailrag.retrieve.evaluate import CHUNKERS, QUESTIONS_FILE, first_correct_rank

TOP_K = 3
PAGE_FILE = ROOT / "eval" / "marking.html"
TEMPLATE_FILE = Path(__file__).with_name("marking_template.html")


def mark_id(question: str, text: str) -> str:
    """A short code for one question + passage pair.

    It says nothing about the chunker. If a question is reworded its code
    changes, so an old mark is never applied to a different question.
    """
    return hashlib.sha1(f"{question}\n{text}".encode()).hexdigest()[:12]


def search_all(questions: list[dict]) -> dict[str, list[list[dict]]]:
    """Top results for every question: {"fixed": [hits of q1, hits of q2, ...], ...}"""
    embedder = Embedder()
    vectors = [embedder.question(q["question"]) for q in questions]
    client = store.open_client()
    results = {}
    for name in CHUNKERS:
        collection = store.get_collection(client, name)
        results[name] = [store.search(collection, v, k=TOP_K) for v in vectors]
    return results


def has_quote(text: str, quotes: list[str]) -> bool:
    return first_correct_rank([text], quotes) is not None


def rows_to_mark(questions: list[dict], results: dict) -> list[dict]:
    """Every result that needs a human mark, shuffled within each question."""
    shuffler = random.Random(0)  # fixed seed: the same page every time
    rows = []
    for i, item in enumerate(questions):
        pool = {}
        for name in CHUNKERS:
            for hit in results[name][i]:
                if not has_quote(hit["text"], item["quotes"]):
                    pool[mark_id(item["question"], hit["text"])] = {
                        "number": i + 1,
                        "question": item["question"],
                        "case": f"{hit['case_name']} ({hit['year']})",
                        "text": hit["text"],
                    }
        group = [{"id": id_, **row} for id_, row in sorted(pool.items())]
        shuffler.shuffle(group)
        rows += group
    return rows


def judge(questions: list[dict], results: dict, marks: dict[str, str]) -> dict[str, list[list[bool | None]]]:
    """True/False for each result, or None if nobody has marked it yet."""
    verdicts = {}
    for name in CHUNKERS:
        verdicts[name] = []
        for item, hits in zip(questions, results[name]):
            row = []
            for hit in hits:
                if has_quote(hit["text"], item["quotes"]):
                    row.append(True)
                else:
                    mark = marks.get(mark_id(item["question"], hit["text"]))
                    row.append(None if mark is None else mark == "yes")
            verdicts[name].append(row)
    return verdicts


def make() -> None:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    rows = rows_to_mark(questions, search_all(questions))
    # "<" is escaped so that no text in a judgment can end the script block.
    data = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    page = TEMPLATE_FILE.read_text(encoding="utf-8").replace("__ROWS__", data)
    PAGE_FILE.write_text(page, encoding="utf-8")
    print(f"{len(rows)} passages to mark, for {len({r['number'] for r in rows})} questions")
    print(f"Open {PAGE_FILE} in your browser.")


def score(marks_file: Path) -> None:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    marks = json.loads(marks_file.read_text(encoding="utf-8"))
    verdicts = judge(questions, search_all(questions), marks)

    # Only compare questions where every result of BOTH chunkers is marked.
    done = [i for i in range(len(questions))
            if all(v is not None for name in CHUNKERS for v in verdicts[name][i])]
    print(f"Fully marked: {len(done)} of {len(questions)} questions")
    if not done:
        return

    print(f"\n{'':<8}top result correct   any of top {TOP_K} correct   share of top {TOP_K} correct")
    for name in CHUNKERS:
        rows = [verdicts[name][i] for i in done]
        first = sum(r[0] for r in rows) / len(rows)
        anywhere = sum(any(r) for r in rows) / len(rows)
        share = sum(sum(r) for r in rows) / sum(len(r) for r in rows)
        print(f"{name:<8}{first:>18.0%}   {anywhere:>20.0%}   {share:>22.0%}")

    counts = [(sum(verdicts["fixed"][i]), sum(verdicts["para"][i])) for i in done]
    print(f"\nMore correct results: fixed on {sum(a > b for a, b in counts)} questions, "
          f"para on {sum(b > a for a, b in counts)}, same on {sum(a == b for a, b in counts)}")


def main() -> None:
    if sys.argv[1:] == ["make"]:
        make()
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(Path(sys.argv[2]))
    else:
        raise SystemExit("Use: marking make   or   marking score eval/marks.json")


if __name__ == "__main__":
    main()
