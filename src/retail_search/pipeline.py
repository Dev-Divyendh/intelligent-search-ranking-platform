from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .catalogue import load_products
from .models import Models, Vectors
from .offline import load_vectors
from .opensearch_backend import OSBackend, client
from .retrieval import BRANCH_DEPTH, RERANK_DEPTH, Backend, LocalBackend, Scored, fuse
from .schema import BackendName, Filters, Hit, Product, SearchRequest, SearchResponse


class Neural(Protocol):
    def query_vector(self, query: str) -> Vectors: ...
    def pair_scores(self, query: str, passages: Sequence[str]) -> list[float]: ...


@dataclass
class Trace:
    lexical: list[Scored]
    dense: list[Scored]
    fused: list[Scored]
    order: list[str]


class Pipeline:
    def __init__(self, products: list[Product], backend: Backend, models: Neural) -> None:
        self.products = {p.product_id: p for p in products}
        self.backend = backend
        self.models = models

    def _eligible(self, hits: list[Scored], filters: Filters) -> list[Scored]:
        seen: set[str] = set()
        valid: list[Scored] = []
        for hit in hits:
            if hit.pid not in seen and filters.allows(self.products[hit.pid]):
                seen.add(hit.pid)
                valid.append(hit)
        return valid

    def run(self, req: SearchRequest) -> tuple[SearchResponse, Trace]:
        f, q, mode = req.filters, req.query, req.mode
        lexical: list[Scored] = []
        dense: list[Scored] = []
        fused: list[Scored] = []
        reranked = 0
        if mode != "dense":
            lexical = self._eligible(self.backend.lexical(q, f, BRANCH_DEPTH), f)
        if mode != "bm25":
            dense = self._eligible(
                self.backend.dense(self.models.query_vector(q), f, BRANCH_DEPTH), f
            )
        if mode == "bm25":
            selected, kind = lexical, "bm25_with_exact_boosts"
        elif mode == "dense":
            selected = dense
            kind = "opensearch_knn_score" if self.backend.name == "opensearch" else "cosine"
        else:
            fused = fuse([lexical, dense])
            selected, kind = fused, "reciprocal_rank_sum"
        if mode == "rerank":
            head = fused[:RERANK_DEPTH]
            scores = self.models.pair_scores(q, [self.products[h.pid].passage() for h in head])
            selected = sorted(
                (Scored(h.pid, s) for h, s in zip(head, scores, strict=True)),
                key=lambda h: -h.score,
            )
            kind, reranked = "cross_encoder_logit", len(selected)
        order = [h.pid for h in selected]
        if mode == "rerank":
            order.extend(h.pid for h in fused[RERANK_DEPTH:])
        lr = {h.pid: i for i, h in enumerate(lexical, 1)}
        dr = {h.pid: i for i, h in enumerate(dense, 1)}
        fr = dict(fused)
        hits = [
            Hit(
                rank=i,
                product=self.products[h.pid],
                score=h.score,
                bm25_rank=lr.get(h.pid),
                dense_rank=dr.get(h.pid),
                rrf_score=fr.get(h.pid),
            )
            for i, h in enumerate(selected[: req.limit], 1)
        ]
        return SearchResponse(
            backend=self.backend.name,
            mode=mode,
            score_kind=kind,
            candidate_counts={
                "bm25": len(lexical),
                "dense": len(dense),
                "fused": len(fused),
                "reranked": reranked,
            },
            hits=hits,
        ), Trace(lexical, dense, fused, order)

    def search(self, req: SearchRequest) -> SearchResponse:
        return self.run(req)[0]

    def close(self) -> None:
        if isinstance(self.backend, OSBackend):
            self.backend.conn.close()


def open_pipeline(backend: BackendName) -> Pipeline:
    products = load_products()
    meta, vectors = load_vectors(products)
    index: Backend = (
        LocalBackend(products, vectors) if backend == "local" else OSBackend(client(), meta)
    )
    return Pipeline(products, index, Models())
