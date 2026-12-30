"""Hybrid search: run vector search and keyword search, then join the results.

We can't add the two scores together: a vector score of 0.8 and a keyword
score of 14 are on different scales. So we use only the RANKS, with a method
called reciprocal rank fusion (RRF). In each list, a chunk earns

    1 / (60 + rank)

and its points from both lists are added. A chunk that both searches like
rises to the top. The 60 is the usual value: it stops one first place from
outweighing good places in both lists.
"""

from collections import defaultdict

from bailrag.retrieve import store
from bailrag.retrieve.embed import Embedder
from bailrag.retrieve.keyword import KeywordIndex

COLLECTION = "fixed"  # chunker A: slightly ahead in our tests (see README)
CANDIDATES = 50       # how many results each search hands over
RRF_CONSTANT = 60


def fuse(rankings: list[list[str]]) -> list[str]:
    """Join several ranked lists of ids into one, best first."""
    points = defaultdict(float)
    for ranking in rankings:
        for rank, id_ in enumerate(ranking, start=1):
            points[id_] += 1 / (RRF_CONSTANT + rank)
    return sorted(points, key=lambda id_: (-points[id_], id_))


class Searcher:
    """Loads everything once, then answers as many questions as you like."""

    def __init__(self, embedder=None, collection=None) -> None:
        self.embedder = embedder or Embedder()
        if collection is None:
            collection = store.get_collection(store.open_client(), COLLECTION)
        self.collection = collection
        if collection.count() == 0:
            raise SystemExit("The index is empty. Run: python -m bailrag.retrieve.index")

        saved = collection.get(include=["documents", "metadatas"])
        self.ids = saved["ids"]
        self.chunks = {
            id_: {"chunk_id": id_, "text": text, **meta}
            for id_, text, meta in zip(saved["ids"], saved["documents"], saved["metadatas"])
        }
        self.keywords = KeywordIndex(saved["documents"])

    def vector_ids(self, question: str, k: int) -> list[str]:
        hits = store.search(self.collection, self.embedder.question(question), k=k)
        return [hit["chunk_id"] for hit in hits]

    def keyword_ids(self, question: str, k: int) -> list[str]:
        return [self.ids[i] for i in self.keywords.search(question, k)]

    def search(self, question: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
        """The k best chunks. mode is "vector", "keyword" or "hybrid"."""
        if mode == "vector":
            ids = self.vector_ids(question, k)
        elif mode == "keyword":
            ids = self.keyword_ids(question, k)
        elif mode == "hybrid":
            ids = fuse([self.vector_ids(question, CANDIDATES), self.keyword_ids(question, CANDIDATES)])
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return [self.chunks[id_] for id_ in ids[:k]]
