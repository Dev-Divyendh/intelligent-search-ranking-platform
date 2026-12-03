from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from opensearchpy import OpenSearch

from .catalogue import digest
from .models import Vectors
from .offline import Manifest
from .retrieval import Scored
from .schema import BackendName, Filters, Product

type Body = dict[str, Any]
MAPPING = Path("config/index.json")


def client() -> OpenSearch:
    return OpenSearch(
        [os.environ.get("OPENSEARCH_URL", "http://127.0.0.1:9200")],
        timeout=20,
        max_retries=1,
        retry_on_timeout=True,
    )


def index_name(meta: Manifest) -> str:
    return (
        "retail-products-v1-" + digest(meta.model_dump_json().encode() + MAPPING.read_bytes())[:16]
    )


def check_identity(conn: OpenSearch, name: str, meta: Manifest) -> None:
    remote = conn.indices.get_mapping(index=name)[name]["mappings"]["_meta"]
    if (
        remote.get("catalogue_sha256") != meta.catalogue_sha256
        or remote.get("vectors_sha256") != meta.embeddings_sha256
    ):
        raise ValueError("OpenSearch snapshot differs from the catalogue")


def validate_snapshot(conn: OpenSearch, meta: Manifest) -> None:
    name = index_name(meta)
    check_identity(conn, name, meta)
    if conn.count(index=name)["count"] != meta.count:
        raise ValueError("Incomplete OpenSearch index")


def publish(conn: OpenSearch, products: list[Product], vectors: Vectors, meta: Manifest) -> str:
    name = index_name(meta)
    if conn.indices.exists(index=name):
        check_identity(conn, name, meta)
        count = conn.count(index=name)["count"]
        if count == meta.count:
            return name
        if count > meta.count:
            raise ValueError("Unexpected documents in snapshot")
    else:
        body: Body = json.loads(MAPPING.read_bytes())
        body["mappings"]["_meta"] = {
            "catalogue_sha256": meta.catalogue_sha256,
            "vectors_sha256": meta.embeddings_sha256,
        }
        conn.indices.create(index=name, body=body)
    for start in range(0, len(products), 128):
        actions: list[Body] = []
        for i, p in enumerate(products[start : start + 128], start):
            actions.extend(
                [
                    {"index": {"_id": p.product_id, "_index": name}},
                    {
                        **p.model_dump(),
                        "attribute_text": p.attribute_text(),
                        "embedding": vectors[i].tolist(),
                    },
                ]
            )
        resp = conn.bulk(body=actions)
        if resp.get("errors") is not False:
            raise RuntimeError(f"Bulk indexing failed: {resp['items'][:1]}")
    conn.indices.refresh(index=name)
    validate_snapshot(conn, meta)
    return name


def clauses(f: Filters) -> list[Body]:
    parts: list[Body] = []
    for field, value in (
        ("brand.keyword", f.brand),
        ("category.keyword", f.category),
        ("availability", f.availability),
    ):
        if value is not None:
            parts.append({"term": {field: value}})
    bounds = {k: v for k, v in (("gte", f.min_price), ("lte", f.max_price)) if v is not None}
    if bounds:
        parts.append({"range": {"price": bounds}})
    return parts


class OSBackend:
    name: BackendName = "opensearch"

    def __init__(self, conn: OpenSearch, meta: Manifest) -> None:
        validate_snapshot(conn, meta)
        self.conn = conn
        self.index = index_name(meta)

    def _search(self, query: Body, limit: int) -> list[Scored]:
        resp = self.conn.search(
            index=self.index,
            body={
                "size": limit,
                "_source": False,
                "track_total_hits": False,
                "query": query,
                "sort": [{"_score": "desc"}, {"product_id": "asc"}],
            },
            params={"request_cache": "false"},
        )
        if resp.get("timed_out") or resp["_shards"]["failed"]:
            raise RuntimeError("Incomplete OpenSearch response")
        return [Scored(str(h["_id"]), float(h["_score"])) for h in resp["hits"]["hits"]]

    def lexical(self, query: str, filters: Filters, limit: int) -> list[Scored]:
        should: list[Body] = [
            {"term": {"product_id": {"value": query.lower(), "boost": 35}}},
            {"term": {"title.keyword": {"value": query.lower(), "boost": 12}}},
            {
                "multi_match": {
                    "query": query,
                    "type": "most_fields",
                    "fields": [
                        "title^5",
                        "brand^2",
                        "category^2",
                        "attribute_text^2",
                        "description",
                    ],
                }
            },
        ]
        return self._search(
            {"bool": {"should": should, "minimum_should_match": 1, "filter": clauses(filters)}},
            limit,
        )

    def dense(self, vector: Vectors, filters: Filters, limit: int) -> list[Scored]:
        field: Body = {"vector": vector.tolist(), "k": limit}
        bounds = clauses(filters)
        if bounds:
            field["filter"] = {"bool": {"filter": bounds}}
        return self._search({"knn": {"embedding": field}}, limit)
