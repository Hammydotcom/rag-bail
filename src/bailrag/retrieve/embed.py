"""Turn text into vectors (embeddings) on the laptop's CPU.

A vector here is a list of 384 numbers. The model was trained so that texts
with similar meaning get vectors pointing in similar directions. Searching
then means: embed the question, and find the chunks whose vectors point
closest to it.

The model is BAAI/bge-small-en-v1.5. It reads at most 512 tokens (word
pieces) and silently ignores the rest of a longer text.

The first run downloads the model (about 70 MB) into data/models/.
"""

from collections.abc import Iterator

from fastembed import TextEmbedding

from bailrag.config import DATA_DIR

MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Keep the model with the project. The default is Windows' Temp folder,
# which gets cleaned up now and then, forcing a new download.
MODEL_DIR = DATA_DIR / "models"

# bge was trained with this sentence in front of questions, never in front
# of passages. A short question and a long passage look very different, and
# this hint tells the model which of the two it is reading.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# How many texts go through the model at once. Bigger uses more memory.
BATCH_SIZE = 16


class Embedder:
    def __init__(self) -> None:
        self.model = TextEmbedding(MODEL_NAME, cache_dir=str(MODEL_DIR))

    def passages(self, texts: list[str]) -> Iterator[list[float]]:
        """Yield one vector per chunk text, in the same order."""
        for vector in self.model.embed(texts, batch_size=BATCH_SIZE):
            yield vector.tolist()

    def question(self, text: str) -> list[float]:
        """Return the vector for a single question."""
        return next(iter(self.model.embed([QUERY_PREFIX + text]))).tolist()
