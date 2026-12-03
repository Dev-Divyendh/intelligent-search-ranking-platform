from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from retail_search.models import Vectors
from retail_search.pipeline import Pipeline
from retail_search.retrieval import LocalBackend, Scored, fuse
from retail_search.schema import MODES, BackendName, Filters, Mode, Product, SearchRequest


def test_fusion_arithmetic_and_dedup() -> None:
    r = fuse(
        [[Scored("a", 100), Scored("b", 8), Scored("a", 3)], [Scored("b", 0.9), Scored("c", 0.8)]]
    )
    assert [h.pid for h in r] == ["b", "a", "c"]
    assert dict(r) == pytest.approx({"a": 1 / 61, "b": 1 / 62 + 1 / 61, "c": 1 / 62})
    assert [h.pid for h in fuse([[Scored("z", 0.01)], [Scored("a", 700)]])] == ["a", "z"]
    assert not fuse([[], []])
    with pytest.raises(ValueError):
        fuse([], -1)


class Unfiltered:
    name: BackendName = "local"

    def __init__(self, products: list[Product]) -> None:
        self.ids = [p.product_id for p in products]

    def lexical(self, query: str, filters: Filters, limit: int) -> list[Scored]:
        return [Scored(pid, 2.0) for pid in self.ids[:limit]]

    def dense(self, vector: Vectors, filters: Filters, limit: int) -> list[Scored]:
        return [Scored(pid, 1.0) for pid in self.ids[:limit]]


class RecordPairs:
    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def query_vector(self, query: str) -> Vectors:
        return np.ones(384, dtype=np.float32)

    def pair_scores(self, query: str, passages: Sequence[str]) -> list[float]:
        self.pairs = [(query, t) for t in passages]
        return [float(i) for i in range(len(passages))]


def test_fused_30_limit_order_and_filter_defence(products: list[Product]) -> None:
    model = RecordPairs()
    engine = Pipeline(products[:100], Unfiltered(products[:100]), model)
    req = SearchRequest(query="computer", mode="rerank", filters=Filters(availability=True))
    response, trace = engine.run(req)
    assert len(model.pairs) == response.candidate_counts["reranked"] == 30
    assert model.pairs == [(req.query, engine.products[h.pid].passage()) for h in trace.fused[:30]]
    assert [h.product.product_id for h in response.hits] == [
        h.pid for h in reversed(trace.fused[:30])
    ][:10]
    assert trace.order[30:] == [h.pid for h in trace.fused[30:]]
    assert all(engine.products[pid].availability for pid in trace.order)


@pytest.mark.models
def test_lexical_order(local: Pipeline) -> None:
    p = local.products["CP-03-06"]
    for text in (p.product_id.lower(), p.title):
        assert local.search(SearchRequest(query=text, mode="bm25")).hits[0].product == p
    assert not local.search(SearchRequest(query="xqzxyz", mode="bm25")).hits


@pytest.mark.models
def test_dense_shape_and_self(local: Pipeline) -> None:
    assert isinstance(local.backend, LocalBackend)
    v = local.backend.vectors
    assert v.shape == (504, 384) and v.dtype == np.float32
    hits = local.backend.dense(v[0], Filters(), 100)
    assert len({h.pid for h in hits}) == len(hits) == 100 and hits[0].pid == "CP-01-01"
    assert hits[0].score == pytest.approx(1, abs=1e-5)


@pytest.mark.models
def test_real_cross_encoder_ordering(local: Pipeline) -> None:
    values = local.models.pair_scores(
        "cast iron pan for frying",
        [local.products["OF-01-01"].passage(), local.products["HK-03-01"].passage()],
    )
    assert len(values) == 2 and values[1] > values[0]
    assert local.models.pair_scores("pan", []) == []
    with pytest.raises(ValueError):
        local.models.pair_scores("pan", ["cup"] * 31)


@pytest.mark.models
@pytest.mark.parametrize("mode", MODES)
def test_local_eligibility(local: Pipeline, mode: Mode) -> None:
    p = local.products["HK-06-07"]
    req = SearchRequest(
        query=p.title,
        mode=mode,
        filters=Filters(
            brand=p.brand,
            category=p.category,
            min_price=p.price,
            max_price=p.price,
            availability=False,
        ),
    )
    resp, trace = local.run(req)
    assert [h.product for h in resp.hits] == [p] and all(
        h.pid == p.product_id for h in [*trace.lexical, *trace.dense, *trace.fused]
    )
    assert not local.search(
        SearchRequest(query="tent", mode=mode, filters=Filters(max_price=1))
    ).hits
