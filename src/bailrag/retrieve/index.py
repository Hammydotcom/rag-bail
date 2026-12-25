"""Embed every chunk from both chunkers and store the vectors in Chroma.

Chunker A goes into the collection "fixed" and chunker B into "para".

You can stop this with Ctrl+C and run it again later: chunks that are
already stored with the same text are skipped. If the chunk files change,
only the new or changed chunks are embedded, and old ones are removed.

Run:  python -m bailrag.retrieve.index
"""

import json
import time
from collections import Counter

from bailrag.config import PROCESSED_DIR
from bailrag.retrieve import store
from bailrag.retrieve.embed import Embedder

CHUNKERS = ["fixed", "para"]
SAVE_EVERY = 64  # save after this many chunks, so a stop loses little work


def load_chunks(name: str) -> list[dict]:
    with open(PROCESSED_DIR / f"chunks_{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def check_ids_are_unique(chunks: list[dict]) -> None:
    """Stop early if two chunks share an id: one would be lost or crash the run."""
    counts = Counter(c["chunk_id"] for c in chunks)
    repeated = [chunk_id for chunk_id, n in counts.items() if n > 1]
    if repeated:
        docs = sorted({c["doc_id"] for c in chunks if counts[c["chunk_id"]] > 1})
        raise SystemExit(
            f"{len(repeated)} chunk ids appear more than once, from judgment(s): "
            f"{', '.join(docs)}. Remove the repeat, rebuild the chunks, then run this again."
        )


def sync(collection, chunks: list[dict], embedder) -> int:
    """Make the collection match `chunks`. Returns how many were embedded."""
    saved = collection.get(include=["documents"])
    saved_text = dict(zip(saved["ids"], saved["documents"]))
    wanted_text = {c["chunk_id"]: c["text"] for c in chunks}

    # Remove chunks that no longer exist, or whose text has changed.
    stale = [id_ for id_, text in saved_text.items() if wanted_text.get(id_) != text]
    for i in range(0, len(stale), 1000):
        collection.delete(ids=stale[i:i + 1000])

    todo = [c for c in chunks if saved_text.get(c["chunk_id"]) != c["text"]]
    print(f"  {len(chunks) - len(todo)} already stored, {len(todo)} to embed")

    start = time.perf_counter()
    for i in range(0, len(todo), SAVE_EVERY):
        batch = todo[i:i + SAVE_EVERY]
        store.add_chunks(collection, batch, list(embedder.passages([c["text"] for c in batch])))
        done = i + len(batch)
        minutes_left = (time.perf_counter() - start) / done * (len(todo) - done) / 60
        print(f"\r  {done}/{len(todo)}, about {minutes_left:.0f} min left   ", end="", flush=True)
    if todo:
        print()
    return len(todo)


def main() -> None:
    # Load and check both files first, so a problem shows up before the long part.
    all_chunks = {name: load_chunks(name) for name in CHUNKERS}
    for chunks in all_chunks.values():
        check_ids_are_unique(chunks)

    embedder = Embedder()
    client = store.open_client()
    for name, chunks in all_chunks.items():
        print(f"{name}:")
        collection = store.get_collection(client, name)
        sync(collection, chunks, embedder)
        print(f"  collection now holds {collection.count()} chunks")


if __name__ == "__main__":
    main()
