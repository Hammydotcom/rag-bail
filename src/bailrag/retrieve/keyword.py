"""Keyword search with BM25, the classic formula behind many search engines.

Vector search compares meaning. Keyword search compares the actual words, so
it is good at exact terms: "UAPA", "sureties", a section number, a name.

A chunk scores points for every word it shares with the question:
  - a RARE word is worth more than a common one ("rakhi" beats "bail")
  - repeating a word helps, but less and less each time
  - a long chunk is marked down a little, since it contains more words anyway

It only matches exact words: "surety" does not match "sureties".
"""

import math
import re
from collections import Counter, defaultdict

# How quickly repeating a word stops helping, and how much length matters.
# These are the usual textbook values; we have not tuned them.
K1 = 1.2
B = 0.75

# Words too common to tell chunks apart.
STOP_WORDS = set(
    "a an the is are was be been can could should must of to in on for and or if does do "
    "did has have with by that this it its at as not who from just because".split()
)


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP_WORDS]


class KeywordIndex:
    def __init__(self, texts: list[str]) -> None:
        # For each word: which chunks contain it, and how many times.
        self.found_in = defaultdict(list)
        self.lengths = []
        for i, text in enumerate(texts):
            counts = Counter(words(text))
            self.lengths.append(sum(counts.values()))
            for word, count in counts.items():
                self.found_in[word].append((i, count))
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1)

    def rarity(self, word: str) -> float:
        """High for a word in few chunks, near 0 for a word in almost all."""
        having = len(self.found_in.get(word, []))
        return math.log(1 + (len(self.lengths) - having + 0.5) / (having + 0.5))

    def search(self, question: str, k: int) -> list[int]:
        """Positions of the k best chunks, best first."""
        scores = defaultdict(float)
        for word in sorted(set(words(question))):
            rarity = self.rarity(word)
            for i, count in self.found_in.get(word, []):
                length = 1 - B + B * self.lengths[i] / self.average_length
                scores[i] += rarity * count * (K1 + 1) / (count + K1 * length)
        # Best score first; on a tie, the earlier chunk, so results never vary.
        return sorted(scores, key=lambda i: (-scores[i], i))[:k]
