"""Compare chunker A (fixed) and chunker B (para) on questions with known answers.

Each question in eval/questions.json comes with one or more `quotes`: short
phrases copied from the passage that answers it. A search result counts as
correct if its text contains one of those quotes.

Why quotes and not chunk ids? A and B cut the text differently, so their
chunks can't be compared directly. The same quote works for both. It also
gives credit when another judgment repeats the same passage.

For each question we note the rank of the first correct result (1 = top):
  hit@k   share of questions with a correct result in the top k
  MRR     average of 1/rank: 1.0 if always first, 0.5 if always second.
          No correct result in the top 10 counts as 0.

Run:  python -m bailrag.retrieve.evaluate
"""

import json
import unicodedata

from bailrag.config import ROOT
from bailrag.retrieve import store
from bailrag.retrieve.embed import Embedder

QUESTIONS_FILE = ROOT / "eval" / "questions.json"
CHUNKERS = ["fixed", "para"]
TOP_K = 10


def squash(text: str) -> str:
    """Keep only lowercase letters and digits.

    PDF text has stray spaces and joined letters (one 'ff' character instead
    of two), so an exact comparison would miss matches a reader would accept.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in text if ch.isalnum())


def first_correct_rank(texts: list[str], quotes: list[str]) -> int | None:
    """Position (from 1) of the first text containing any quote, or None."""
    wanted = [squash(q) for q in quotes]
    for rank, text in enumerate(texts, start=1):
        squashed = squash(text)
        if any(w in squashed for w in wanted):
            return rank
    return None


def hit_at(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks)


def head_to_head(a: list[int | None], b: list[int | None]) -> tuple[int, int, int]:
    """How many questions A ranked better, B ranked better, and ties."""
    miss = TOP_K + 1
    pairs = [(x or miss, y or miss) for x, y in zip(a, b)]
    return sum(x < y for x, y in pairs), sum(y < x for x, y in pairs), sum(x == y for x, y in pairs)


def check_quotes(questions: list[dict], collections: dict) -> None:
    """Stop if a quote is not inside any chunk: that question could never be answered."""
    for name, collection in collections.items():
        texts = [squash(t) for t in collection.get(include=["documents"])["documents"]]
        for item in questions:
            if not any(squash(q) in t for q in item["quotes"] for t in texts):
                raise SystemExit(f"No {name} chunk contains the quote for: {item['question']}")


def main() -> None:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    client = store.open_client()
    collections = {name: store.get_collection(client, name) for name in CHUNKERS}
    check_quotes(questions, collections)

    embedder = Embedder()
    ranks = {name: [] for name in CHUNKERS}
    print("Rank of the first correct result (- means not in the top 10)\n")
    print("fixed  para  question")
    for item in questions:
        vector = embedder.question(item["question"])
        for name, collection in collections.items():
            texts = [hit["text"] for hit in store.search(collection, vector, k=TOP_K)]
            ranks[name].append(first_correct_rank(texts, item["quotes"]))
        a, b = (ranks[name][-1] or "-" for name in CHUNKERS)
        print(f"{a:>5}  {b:>4}  {item['question']}")

    print(f"\n{len(questions)} questions   hit@1   hit@3   hit@5   hit@10   MRR")
    for name in CHUNKERS:
        r = ranks[name]
        print(f"{name:<13}  {hit_at(r, 1):5.0%}   {hit_at(r, 3):5.0%}   {hit_at(r, 5):5.0%}   "
              f"{hit_at(r, 10):6.0%}   {mrr(r):.2f}")

    a_wins, b_wins, ties = head_to_head(ranks["fixed"], ranks["para"])
    print(f"\nfixed better on {a_wins}, para better on {b_wins}, same on {ties}")


if __name__ == "__main__":
    main()
