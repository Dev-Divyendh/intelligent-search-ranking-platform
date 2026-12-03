from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from .catalogue import ART, catalogue_bytes, digest
from .models import BGE, Models, Vectors, file_hash
from .schema import Product, StrictModel

RECIPE = "bge-cls-unit-title-brand-category-description-id-attrs-v1"


class Manifest(StrictModel):
    catalogue_sha256: str
    embeddings_sha256: str
    model_revision: str
    recipe: str
    count: int
    dimension: int
    filename: str


def check_vectors(v: Vectors, count: int) -> None:
    if (
        v.dtype != np.float32
        or v.shape != (count, 384)
        or not np.isfinite(v).all()
        or not np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Expected finite unit-length float32 384-vectors")


def build_vectors(products: list[Product], models: Models, directory: Path = ART) -> Manifest:
    vectors = models.encode(
        [f"{p.passage()} {p.product_id}. {p.attribute_text()}" for p in products]
    )
    check_vectors(vectors, len(products))
    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".npy", delete=False) as f:
        np.save(f, vectors, allow_pickle=False)
        path = Path(f.name)
    fingerprint = file_hash(path)
    name = f"vectors-{fingerprint}.npy"
    path.replace(directory / name)
    meta = Manifest(
        catalogue_sha256=digest(catalogue_bytes(products)),
        embeddings_sha256=fingerprint,
        model_revision=BGE.revision,
        recipe=RECIPE,
        count=len(products),
        dimension=384,
        filename=name,
    )
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as f:
        f.write(meta.model_dump_json(indent=2) + "\n")
        path = Path(f.name)
    path.replace(directory / "index.json")
    return meta


def load_vectors(products: list[Product], directory: Path = ART) -> tuple[Manifest, Vectors]:
    m = Manifest.model_validate_json((directory / "index.json").read_bytes())
    if (
        m.catalogue_sha256 != digest(catalogue_bytes(products))
        or m.model_revision != BGE.revision
        or m.recipe != RECIPE
        or m.dimension != 384
        or m.count != len(products)
        or m.filename != f"vectors-{m.embeddings_sha256}.npy"
    ):
        raise ValueError("Index manifest mismatch")
    path = directory / m.filename
    if file_hash(path) != m.embeddings_sha256:
        raise ValueError("Embedding checksum mismatch")
    v: Vectors = np.load(path, allow_pickle=False)
    check_vectors(v, len(products))
    return m, v
