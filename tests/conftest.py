from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from retail_search.catalogue import load_products
from retail_search.models import MODEL_DIR, Models
from retail_search.offline import load_vectors
from retail_search.opensearch_backend import OSBackend, client
from retail_search.pipeline import Pipeline
from retail_search.retrieval import LocalBackend
from retail_search.schema import Product


@pytest.fixture(scope="session")
def products() -> list[Product]:
    return load_products()


@pytest.fixture(scope="session")
def neural() -> Models:
    if not (MODEL_DIR / "minilm/model.onnx").exists():
        pytest.skip("Run retail-search models")
    return Models()


@pytest.fixture(scope="session")
def local(products: list[Product], neural: Models) -> Pipeline:
    _, v = load_vectors(products)
    return Pipeline(products, LocalBackend(products, v), neural)


@pytest.fixture(scope="session")
def live(products: list[Product], neural: Models) -> Iterator[Pipeline]:
    if os.environ.get("SEARCH_LIVE_TESTS") != "1":
        pytest.skip("Set SEARCH_LIVE_TESTS=1 with a populated node")
    m, _ = load_vectors(products)
    c = client()
    try:
        yield Pipeline(products, OSBackend(c, m), neural)
    finally:
        c.close()
