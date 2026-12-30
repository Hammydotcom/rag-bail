"""Compare vector, keyword and hybrid search on the 30 test questions.

Uses the automatic marking from evaluate.py (a result is correct if it
contains a known quote), so the scores are lower than a person would give.

Run:  python -m bailrag.retrieve.compare_search
"""

import json

from bailrag.retrieve.evaluate import QUESTIONS_FILE, TOP_K, first_correct_rank, head_to_head, hit_at, mrr
from bailrag.retrieve.hybrid import Searcher

MODES = ["vector", "keyword", "hybrid"]


def main() -> None:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    searcher = Searcher()
    ranks = {mode: [] for mode in MODES}

    print("Rank of the first correct result (- means not in the top 10)\n")
    print("vector  keyword  hybrid  question")
    for number, item in enumerate(questions, start=1):
        for mode in MODES:
            texts = [hit["text"] for hit in searcher.search(item["question"], k=TOP_K, mode=mode)]
            ranks[mode].append(first_correct_rank(texts, item["quotes"]))
        v, w, h = (ranks[mode][-1] or "-" for mode in MODES)
        print(f"{v:>6}  {w:>7}  {h:>6}  {number}. {item['question']}")

    print(f"\n{'':<9} hit@1   hit@3   hit@5   hit@10   MRR")
    for mode in MODES:
        r = ranks[mode]
        print(f"{mode:<9} {hit_at(r, 1):5.0%}   {hit_at(r, 3):5.0%}   {hit_at(r, 5):5.0%}   "
              f"{hit_at(r, 10):6.0%}   {mrr(r):.2f}")

    better, worse, same = head_to_head(ranks["hybrid"], ranks["vector"])
    print(f"\nhybrid against vector: better on {better}, worse on {worse}, same on {same}")


if __name__ == "__main__":
    main()
