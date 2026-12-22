"""Split each judgment into chunks, two different ways, so we can compare.

Why chunk at all? Later we'll turn text into vectors and search them. A
whole judgment (often 20,000+ characters) is too long for one vector: its
meaning gets blurred. Small pieces let the search find the exact passage
that answers a question.

We measure size in WORDS, not tokens. We haven't chosen the embedding
model yet, and each model counts tokens a bit differently. For English,
1 word is roughly 1.3 tokens, so 300 words is about 400 tokens.

Chunker A, fixed size: slide a 300-word window along the text, moving 250
words at a time, so neighbouring chunks share 50 words (the "overlap").
Simple and predictable, but it cuts wherever the count runs out, even in
the middle of a sentence or argument.

Chunker B, paragraph-aware: judges number their paragraphs, and each one
usually makes one point. We keep whole paragraphs together: small ones are
grouped until the chunk is big enough, and a paragraph that is too long on
its own is cut with the fixed-size method.

Every chunk carries the case name, date, citation, bench and the paragraph
numbers it covers, so an answer can always cite "Case X, para 12".
Paragraph 0 means text before the first numbered paragraph.

Run:  python -m bailrag.ingest.chunk
Output: data/processed/chunks_fixed.jsonl and data/processed/chunks_para.jsonl
"""

import json
import re

from bailrag.config import PROCESSED_DIR

CHUNK_WORDS = 300     # chunker A window size, and chunker B's upper limit
OVERLAP_WORDS = 50    # words shared by neighbouring chunks in chunker A
MIN_WORDS = 100       # chunker B keeps adding paragraphs until at least this

# The paragraph number at the start of a paragraph: "12. The appeal..."
# Older reports put the judge's name first: "A.K. PATNAIK, J. 1. Heard..."
PARA_NUMBER_RE = re.compile(r"^(?:.{0,60}?\bJ\.\s+)?(\d{1,3})\.\s")

META_FIELDS = ["doc_id", "case_name", "date", "citation", "neutral_citation", "bench"]


# ---------- reading paragraphs and their numbers ----------


def numbered_paragraphs(body: str) -> list[tuple[int, str]]:
    """Split the body into (paragraph_number, text) pairs."""
    result = []
    current_number = 0
    for text in body.split("\n\n"):
        if not text.strip():
            continue
        match = PARA_NUMBER_RE.match(text)
        if match:
            current_number = int(match.group(1))
        result.append((current_number, text))
    return result


def make_chunk(doc: dict, strategy: str, index: int, text: str, paras: list[int]) -> dict:
    chunk = {field: doc[field] for field in META_FIELDS}
    chunk.update({
        "chunk_id": f"{doc['doc_id']}_{strategy}_{index:03d}",
        "strategy": strategy,
        "para_start": min(paras),
        "para_end": max(paras),
        "n_words": len(text.split()),
        "text": text,
    })
    return chunk


# ---------- chunker A: fixed size with overlap ----------


def windows(n_items: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Start/end positions of sliding windows over n_items.

    windows(700, 300, 50) -> [(0, 300), (250, 550), (500, 700)]
    """
    step = size - overlap
    spans = []
    start = 0
    while True:
        end = min(start + size, n_items)
        spans.append((start, end))
        if end == n_items:
            return spans
        start += step


def chunk_fixed(doc: dict, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[dict]:
    # Flatten the body into one list of words, remembering which paragraph
    # each word came from, so each chunk knows the paragraphs it covers.
    words, word_paras = [], []
    for number, text in numbered_paragraphs(doc["body"]):
        for word in text.split():
            words.append(word)
            word_paras.append(number)

    chunks = []
    if not words:
        return chunks
    for i, (start, end) in enumerate(windows(len(words), size, overlap)):
        text = " ".join(words[start:end])
        chunks.append(make_chunk(doc, "fixed", i, text, word_paras[start:end]))
    return chunks


# ---------- chunker B: paragraph-aware ----------


def chunk_paragraphs(doc: dict, max_words: int = CHUNK_WORDS, min_words: int = MIN_WORDS) -> list[dict]:
    chunks = []
    group_texts, group_paras, group_words = [], [], 0

    def flush():
        nonlocal group_texts, group_paras, group_words
        if group_texts:
            text = "\n\n".join(group_texts)
            chunks.append(make_chunk(doc, "para", len(chunks), text, group_paras))
        group_texts, group_paras, group_words = [], [], 0

    for number, text in numbered_paragraphs(doc["body"]):
        n = len(text.split())

        # Too long for one chunk: close the current group, then cut this
        # paragraph into overlapping pieces (each still labelled with its number).
        if n > max_words:
            flush()
            words = text.split()
            for start, end in windows(n, max_words, OVERLAP_WORDS):
                piece = " ".join(words[start:end])
                chunks.append(make_chunk(doc, "para", len(chunks), piece, [number]))
            continue

        # Adding this paragraph would make the group too big: close it first,
        # but only if the group is already big enough to stand alone. (So a
        # chunk can go a little over max_words, up to max + min, rather than
        # leaving a tiny chunk behind. A whole paragraph beats an exact size.)
        if group_words + n > max_words and group_words >= min_words:
            flush()

        group_texts.append(text)
        group_paras.append(number)
        group_words += n

    flush()
    return chunks


# ---------- running both over every document ----------


def main() -> None:
    outputs = {
        "fixed": (chunk_fixed, PROCESSED_DIR / "chunks_fixed.jsonl"),
        "para": (chunk_paragraphs, PROCESSED_DIR / "chunks_para.jsonl"),
    }
    files = {name: open(path, "w", encoding="utf-8") for name, (_, path) in outputs.items()}
    stats = {name: [] for name in outputs}

    try:
        with open(PROCESSED_DIR / "documents.jsonl", encoding="utf-8") as src:
            for line in src:
                doc = json.loads(line)
                for name, (chunker, _) in outputs.items():
                    for chunk in chunker(doc):
                        files[name].write(json.dumps(chunk, ensure_ascii=False) + "\n")
                        stats[name].append(chunk["n_words"])
    finally:
        for f in files.values():
            f.close()

    for name, sizes in stats.items():
        sizes.sort()
        print(
            f"{name:5}: {len(sizes)} chunks, words per chunk: "
            f"min {sizes[0]}, median {sizes[len(sizes) // 2]}, max {sizes[-1]}"
            f"  -> {outputs[name][1]}"
        )


if __name__ == "__main__":
    main()
