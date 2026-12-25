"""A small trial: embed 100 chunks, time it, store them, ask one question.

This checks that every part works, and tells us how long the full run will
take on this laptop, before we commit to embedding all 14,000+ chunks.

Run:  python -m bailrag.retrieve.trial
      python -m bailrag.retrieve.trial "your own question"
"""

import json
import sys
import time

from bailrag.config import PROCESSED_DIR
from bailrag.retrieve import store
from bailrag.retrieve.embed import Embedder

SAMPLE_SIZE = 100
DEFAULT_QUESTION = "When can a court cancel bail that was already granted?"


def load_chunks(name: str) -> list[dict]:
    with open(PROCESSED_DIR / f"chunks_{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def spread_sample(items: list, size: int) -> list:
    """Pick items evenly from start to end.

    The first 100 chunks would come from only a few 2010 judgments. Spreading
    them out gives a mix of years and lengths, so the timing is fairer.
    """
    if len(items) <= size:
        return items
    return [items[i * len(items) // size] for i in range(size)]


def main() -> None:
    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION
    para_chunks = load_chunks("para")
    total = len(para_chunks) + len(load_chunks("fixed"))
    sample = spread_sample(para_chunks, SAMPLE_SIZE)

    print("Loading the model (the first run downloads about 70 MB)...")
    embedder = Embedder()

    print(f"Embedding {len(sample)} chunks...")
    start = time.perf_counter()
    vectors = list(embedder.passages([c["text"] for c in sample]))
    seconds = time.perf_counter() - start

    print(f"  numbers per vector: {len(vectors[0])}")
    print(f"  time: {seconds:.1f} s ({len(sample) / seconds:.1f} chunks per second)")
    print(f"  estimate for all {total} chunks: {total * seconds / len(sample) / 60:.0f} minutes")

    collection = store.new_collection(store.open_client(), "trial")
    store.add_chunks(collection, sample, vectors)
    print(f"  stored in Chroma: {collection.count()} chunks")

    print(f"\nQuestion: {question}")
    for rank, hit in enumerate(store.search(collection, embedder.question(question), k=3), start=1):
        print(f"\n{rank}. score {hit['score']:.3f} | {hit['case_name']} ({hit['year']}), "
              f"paras {hit['para_start']}-{hit['para_end']}")
        print(f"   {hit['text'][:300]}...")


if __name__ == "__main__":
    main()
