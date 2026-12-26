"""In-memory BM25 with exact and split identifier tokens."""
from collections import Counter, defaultdict
from math import log1p
from pathlib import PurePosixPath
import re
from typing import Iterable, Protocol

from .syntax import CodeChunk

WORD = re.compile(r"[\w]+(?:\+\+\d*|#)?")
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
K1 = 1.2
B = 0.75


def tokens(text: str) -> set[str]:
    result = set()
    for word in WORD.findall(text):
        result.add(word.casefold())
        result.update(part.casefold() for sub in word.split("_") for part in CAMEL.split(sub) if part)
    return result


class Retriever(Protocol):
    def search(self, query: str, *, repo: str | None = None, limit: int = 5) -> list[tuple[CodeChunk, float]]: ...


class BM25:
    def __init__(self, chunks: Iterable[CodeChunk]):
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.postings = defaultdict(dict)
        self.lengths = {}
        for chunk in self.chunks.values():
            counts = Counter(term for word in WORD.findall(chunk.keywords) for term in tokens(word))
            self.lengths[chunk.id] = counts.total()
            for term, frequency in counts.items():
                self.postings[term][chunk.id] = frequency
        self.average = sum(self.lengths.values()) / max(1, len(self.lengths)) or 1

    def search(self, query: str, *, repo: str | None = None, limit: int = 5) -> list[tuple[CodeChunk, float]]:
        if limit <= 0:
            return []
        scores = defaultdict(float)
        exact_terms = {w.casefold() for w in WORD.findall(query) if len(w) >= 3}
        for term in sorted(tokens(query)):
            postings = self.postings.get(term, {})
            count = len(postings)
            idf = log1p((len(self.chunks) - count + 0.5) / (count + 0.5))
            for chunk_id, frequency in postings.items():
                if repo is not None and self.chunks[chunk_id].citation.repo != repo:
                    continue
                norm = 1 - B + B * self.lengths[chunk_id] / self.average
                scores[chunk_id] += idf * frequency * (K1 + 1) / (frequency + K1 * norm)
        for chunk_id in list(scores):
            chunk = self.chunks[chunk_id]
            stem = PurePosixPath(chunk.citation.path).stem.casefold()
            if stem in exact_terms:
                scores[chunk_id] += 6.0
            if any(sym.kind != "import" and sym.name.casefold() in exact_terms for sym in chunk.symbols):
                scores[chunk_id] += 4.0
        ranked = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:limit]
        return [(self.chunks[chunk_id], scores[chunk_id]) for chunk_id in ranked]
