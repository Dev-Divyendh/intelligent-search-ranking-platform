from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from retail_search.models import BGE, MINILM, Models, Weights, fetch_model
from retail_search.offline import build_vectors, check_vectors, load_vectors
from retail_search.schema import Product


@pytest.mark.models
def test_vector_roundtrip(products: list[Product], neural: Models, tmp_path: Path) -> None:
    selected = products[:3]
    m = build_vectors(selected, neural, tmp_path)
    loaded, v = load_vectors(selected, tmp_path)
    assert loaded == m and v.shape == (3, 384)
    with pytest.raises(ValueError, match="manifest"):
        load_vectors(selected[::-1], tmp_path)
    (tmp_path / m.filename).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_vectors(selected, tmp_path)


def test_bad_vectors() -> None:
    with pytest.raises(ValueError):
        check_vectors(np.ones((2, 6), dtype=np.float32), 2)
    with pytest.raises(ValueError):
        check_vectors(np.zeros((2, 384), dtype=np.float32), 2)


@pytest.mark.models
def test_pinned_weights_and_empty_batch(neural: Models) -> None:
    fetch_model(BGE)
    fetch_model(MINILM)
    assert neural.encode([]).shape == (0, 384)


def test_mismatch_is_not_published(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import retail_search.models as module

    raw = b"unit-fixture"
    checksum = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(module, "TOK_HASH", checksum)

    def get_fixture(url: str, timeout: int) -> BytesIO:
        assert "/resolve/abc/" in url and timeout > 0
        return BytesIO(raw)

    monkeypatch.setattr(module.urllib.request, "urlopen", get_fixture)
    fetch_model(Weights("unit", "example/test", "abc", checksum), tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        fetch_model(Weights("unit", "example/test", "abc", "wrong"), tmp_path)
    assert (tmp_path / "unit/model.onnx").read_bytes() == raw
