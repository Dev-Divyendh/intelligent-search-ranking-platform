from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from opensearchpy.exceptions import TransportError
from pydantic import TypeAdapter

from .pipeline import Pipeline, open_pipeline
from .schema import BackendName, SearchRequest, SearchResponse


def make_app(engine: Pipeline | None = None) -> FastAPI:
    active = engine

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        nonlocal active
        if active is None:
            active = open_pipeline(
                TypeAdapter(BackendName).validate_python(
                    os.environ.get("SEARCH_BACKEND", "opensearch")
                )
            )
        try:
            yield
        finally:
            if engine is None:
                active.close()
                active = None

    api = FastAPI(title="Intelligent Search and Ranking Platform", version="1.0", lifespan=lifespan)

    @api.get("/health")
    def health() -> dict[str, str]:
        if active is None:
            raise HTTPException(503, "Search has not initialized")
        return {"status": "ready", "backend": active.backend.name}

    @api.post("/search", response_model=SearchResponse)
    def search(request: SearchRequest) -> SearchResponse:
        if active is None:
            raise HTTPException(503, "Search has not initialized")
        try:
            return active.search(request)
        except (RuntimeError, TransportError) as exc:
            raise HTTPException(503, "Search backend unavailable or incomplete") from exc

    return api


app = make_app()
