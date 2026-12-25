"""Save chunks and their vectors in Chroma, and search them.

Chroma keeps everything in a folder on disk (CHROMA_DIR), so we embed once
and search as often as we like. A "collection" is like a table: we keep one
per chunker, so that A and B never get mixed up.
"""

from pathlib import Path

import chromadb
from chromadb.config import Settings

from bailrag.config import PROCESSED_DIR

CHROMA_DIR = PROCESSED_DIR / "chroma"

# Saved next to each vector, so that a result can cite its source and a
# search can be filtered, for example by year.
META_FIELDS = ["doc_id", "case_name", "date", "citation", "neutral_citation"]


def open_client(path: Path = CHROMA_DIR):
    return chromadb.PersistentClient(
        path=str(path), settings=Settings(anonymized_telemetry=False)
    )


def new_collection(client, name: str):
    """Create an empty collection, replacing an old one with the same name."""
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    return get_collection(client, name)


def get_collection(client, name: str):
    """Open a collection, creating it if it does not exist yet."""
    return client.get_or_create_collection(
        name,
        # Compare vectors by angle (cosine). Chroma's default is a different measure.
        configuration={"hnsw": {"space": "cosine"}},
        # We make the vectors ourselves, so Chroma must not load its own model.
        embedding_function=None,
    )


def chunk_metadata(chunk: dict) -> dict:
    """Pick the fields to save. Chroma accepts only text and numbers here."""
    meta = {field: chunk[field] or "" for field in META_FIELDS}
    meta["bench"] = ", ".join(chunk["bench"])
    meta["year"] = int(chunk["date"][:4])
    meta["para_start"] = chunk["para_start"]
    meta["para_end"] = chunk["para_end"]
    return meta


def add_chunks(collection, chunks: list[dict], vectors: list[list[float]]) -> None:
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[chunk_metadata(c) for c in chunks],
    )


def search(collection, question_vector: list[float], k: int = 5, where: dict | None = None) -> list[dict]:
    """Return the k closest chunks, best first.

    `where` is an optional filter, for example {"year": {"$gte": 2020}}.
    score = 1 - cosine distance: 1.0 means same direction, 0 means unrelated.
    """
    found = collection.query(query_embeddings=[question_vector], n_results=k, where=where)
    return [
        {"chunk_id": id_, "score": 1 - distance, "text": text, **meta}
        for id_, distance, text, meta in zip(
            found["ids"][0], found["distances"][0], found["documents"][0], found["metadatas"][0]
        )
    ]
