from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from retail_search import opensearch_backend as os_backend
from retail_search.models import Models
from retail_search.offline import Manifest, build_vectors, load_vectors
from retail_search.pipeline import Pipeline
from retail_search.schema import MODES, Filters, Mode, Product, SearchRequest


def test_false_and_zero_in_dsl() -> None:
    assert os_backend.clauses(Filters()) == []
    assert os_backend.clauses(
        Filters(brand="Sonora", category="Outdoors", min_price=0, max_price=1, availability=False)
    ) == [
        {"term": {"brand.keyword": "sonora"}},
        {"term": {"category.keyword": "outdoors"}},
        {"term": {"availability": False}},
        {"range": {"price": {"gte": 0, "lte": 1}}},
    ]


@pytest.mark.opensearch
def test_live_mapping_and_count(live: Pipeline) -> None:
    assert isinstance(live.backend, os_backend.OSBackend)
    c, idx = live.backend.conn, live.backend.index
    m = c.indices.get_mapping(index=idx)[idx]["mappings"]["properties"]
    assert c.count(index=idx)["count"] == 504
    assert m["embedding"]["dimension"] == 384 and m["embedding"]["method"]["name"] == "hnsw"
    assert m["embedding"]["method"]["space_type"] == "cosinesimil"
    assert (
        m["price"]["scaling_factor"] == 100 and m["title"]["fields"]["keyword"]["type"] == "keyword"
    )


@pytest.mark.opensearch
def test_live_lexical_order(live: Pipeline) -> None:
    for pid in ("CP-03-06", "AU-04-01", "HK-06-07", "OD-02-11"):
        assert live.backend.lexical(pid.lower(), Filters(), 100)[0].pid == pid
    p = live.products["AP-03-10"]
    assert live.backend.lexical(p.title, Filters(), 100)[0].pid == p.product_id


@pytest.mark.opensearch
def test_both_raw_branches_enforce_filters(live: Pipeline, neural: Models) -> None:
    vec = neural.query_vector("equipment for seeing the path at night")
    f = Filters(brand="FieldNest", category="outdoors", availability=True, max_price=42)
    assert vec.shape == (384,)
    for hits in (live.backend.dense(vec, f, 100), live.backend.lexical("light", f, 100)):
        assert hits and all(f.allows(live.products[h.pid]) for h in hits)
    assert len(live.backend.dense(vec, Filters(), 100)) == 100 and not live.backend.dense(
        vec, Filters(max_price=1), 100
    )


@pytest.mark.opensearch
@pytest.mark.parametrize("mode", MODES)
def test_live_price_availability(live: Pipeline, mode: Mode) -> None:
    p = live.products["HK-06-07"]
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
    resp, trace = live.run(req)
    assert [h.product for h in resp.hits] == [p]
    assert all(h.pid == p.product_id for h in [*trace.lexical, *trace.dense, *trace.fused])
    assert not live.search(
        SearchRequest(query="tent", mode=mode, filters=Filters(max_price=1))
    ).hits


@pytest.mark.opensearch
def test_resume_partial_snapshot(
    live: Pipeline,
    products: list[Product],
    neural: Models,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(live.backend, os_backend.OSBackend)
    c = live.backend.conn
    isolated = "retail-test-" + uuid4().hex

    def name(_: Manifest) -> str:
        return isolated

    monkeypatch.setattr(os_backend, "index_name", name)
    subset = products[:8]
    m = build_vectors(subset, neural, tmp_path)
    _, v = load_vectors(subset, tmp_path)
    try:
        assert os_backend.publish(c, subset, v, m) == isolated
        c.delete(index=isolated, id=subset[-1].product_id)
        c.indices.refresh(index=isolated)
        with pytest.raises(ValueError, match="Incomplete"):
            os_backend.OSBackend(c, m)
        assert (
            os_backend.publish(c, subset, v, m) == isolated
            and c.count(index=isolated)["count"] == 8
        )
        with pytest.raises(ValueError, match="differs"):
            os_backend.publish(c, subset, v, m.model_copy(update={"catalogue_sha256": "wrong"}))
    finally:
        if c.indices.exists(index=isolated):
            c.indices.delete(index=isolated)
