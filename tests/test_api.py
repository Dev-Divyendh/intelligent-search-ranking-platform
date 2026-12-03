from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from retail_search.api import make_app
from retail_search.pipeline import Pipeline
from retail_search.schema import SearchRequest, SearchResponse


@pytest.mark.models
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": " "},
        {"query": "a" * 257},
        {"query": 23},
        {"query": "abc", "mode": "other"},
        {"query": "abc", "limit": 11},
        {"query": "abc", "limit": 0},
        {"query": "abc", "typo": 1},
        {"query": "abc", "filters": {"min_price": -1}},
        {"query": "abc", "filters": {"availability": "false"}},
        {"query": "abc", "filters": {"min_price": 40, "max_price": 8}},
        {"query": "abc", "filters": {"typo": 1}},
    ],
)
def test_request_validation(local: Pipeline, body: dict[str, object]) -> None:
    with TestClient(make_app(local)) as client:
        assert client.post("/search", json=body).status_code == 422


@pytest.mark.models
def test_real_http_search(local: Pipeline) -> None:
    with TestClient(make_app(local)) as client:
        assert client.get("/health").json() == {"status": "ready", "backend": "local"}
        resp = client.post(
            "/search",
            json={
                "query": "cast iron pan for frying",
                "mode": "rerank",
                "filters": {"category": "HOME AND KITCHEN", "availability": True},
            },
        )
        assert resp.status_code == 200
        result = SearchResponse.model_validate_json(resp.content)
        assert len(result.hits) == 10 and result.candidate_counts["reranked"] == 30
        assert result.hits[0].product.product_id.startswith("HK-03")
        assert all(
            h.product.availability and h.product.category == "home and kitchen" for h in result.hits
        )
        assert all(h.rrf_score is not None for h in result.hits)
        assert [h.score for h in result.hits] == sorted(
            (h.score for h in result.hits), reverse=True
        )


@pytest.mark.models
def test_startup_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARCH_BACKEND", "local")
    with TestClient(make_app()) as client:
        assert client.get("/health").json()["backend"] == "local"
        assert (
            client.post("/search", json={"query": "tent", "filters": {"max_price": 1}}).json()[
                "hits"
            ]
            == []
        )


@pytest.mark.models
def test_backend_failure(local: Pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(request: SearchRequest) -> SearchResponse:
        raise RuntimeError(f"Timeout on {request.mode}")

    monkeypatch.setattr(local, "search", fail)
    with TestClient(make_app(local)) as client:
        assert client.post("/search", json={"query": "tent"}).status_code == 503
