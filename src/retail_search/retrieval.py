from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from typing import NamedTuple, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from .models import Vectors
from .schema import BackendName, Filters, Product

BRANCH_DEPTH = 100
RERANK_DEPTH = 30
RANK_CONSTANT = 60
STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "if",
        "in",
        "into",
        "is",
        "it",
        "no",
        "not",
        "of",
        "on",
        "or",
        "such",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "will",
        "with",
    ]
)


class Scored(NamedTuple):
    pid: str
    score: float


class Backend(Protocol):
    @property
    def name(self) -> BackendName: ...
    def lexical(self, query: str, filters: Filters, limit: int) -> list[Scored]: ...
    def dense(self, vector: Vectors, filters: Filters, limit: int) -> list[Scored]: ...


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def fuse(lists: Sequence[Sequence[Scored]], constant: int = RANK_CONSTANT) -> list[Scored]:
    if constant < 0:
        raise ValueError("Rank constant must be nonnegative")
    scores: dict[str, float] = defaultdict(float)
    for branch in lists:
        seen: set[str] = set()
        for rank, hit in enumerate(branch, 1):
            if hit.pid not in seen:
                scores[hit.pid] += 1 / (constant + rank)
                seen.add(hit.pid)
    return sorted((Scored(pid, s) for pid, s in scores.items()), key=lambda h: (-h.score, h.pid))


class LocalBackend:
    name: BackendName = "local"

    def __init__(self, products: list[Product], vectors: Vectors) -> None:
        self.products = products
        self.vectors = vectors
        fields = [
            (5, [p.title for p in products]),
            (2, [p.brand for p in products]),
            (2, [p.category for p in products]),
            (2, [p.attribute_text() for p in products]),
            (1, [p.description for p in products]),
        ]
        self.indexes = [
            (w, BM25Okapi([tokens(t) for t in texts], k1=1.2, b=0.75)) for w, texts in fields
        ]
        self.terms = [set(tokens(f"{p.passage()} {p.attribute_text()}")) for p in products]

    def lexical(self, query: str, filters: Filters, limit: int) -> list[Scored]:
        terms = tokens(query)
        scores = np.zeros(len(self.products), dtype=np.float64)
        for weight, index in self.indexes:
            scores += weight * index.get_scores(terms)
        hits: list[Scored] = []
        for i, p in enumerate(self.products):
            if not filters.allows(p):
                continue
            exact = 35 * (query.lower() == p.product_id.lower()) + 12 * (
                query.lower() == p.title.lower()
            )
            if exact or not self.terms[i].isdisjoint(terms):
                hits.append(Scored(p.product_id, float(scores[i]) + exact))
        return sorted(hits, key=lambda h: (-h.score, h.pid))[:limit]

    def dense(self, vector: Vectors, filters: Filters, limit: int) -> list[Scored]:
        eligible = [i for i, p in enumerate(self.products) if filters.allows(p)]
        if not eligible:
            return []
        scores = self.vectors[eligible] @ vector
        hits = [
            Scored(self.products[i].product_id, float(s))
            for i, s in zip(eligible, scores, strict=True)
        ]
        return sorted(hits, key=lambda h: (-h.score, h.pid))[:limit]
