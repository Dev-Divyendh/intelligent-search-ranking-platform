from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from tokenizers import Tokenizer

from .catalogue import ART

type Vectors = npt.NDArray[np.float32]
type Input = str | tuple[str, str]


@dataclass(frozen=True)
class Weights:
    key: str
    repo: str
    revision: str
    sha256: str


BGE = Weights(
    "bge",
    "BAAI/bge-small-en-v1.5",
    "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
)
MINILM = Weights(
    "minilm",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
)
TOK_HASH = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
PREFIX = "Represent this sentence for searching relevant passages: "
MODEL_DIR = ART / "models"


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_model(spec: Weights, root: Path = MODEL_DIR) -> None:
    folder = root / spec.key
    folder.mkdir(parents=True, exist_ok=True)
    for remote, checksum in (("tokenizer.json", TOK_HASH), ("onnx/model.onnx", spec.sha256)):
        dest = folder / Path(remote).name
        if not dest.exists() or file_hash(dest) != checksum:
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
                tmp = Path(f.name)
            try:
                url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{remote}"
                with urllib.request.urlopen(url, timeout=120) as source, tmp.open("wb") as out:
                    shutil.copyfileobj(source, out)
                if file_hash(tmp) != checksum:
                    raise ValueError("Model download checksum mismatch")
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
        print(
            f"{spec.repo}@{spec.revision} {dest.name} bytes={dest.stat().st_size} sha256={checksum}",
            flush=True,
        )


class Transformer:
    def __init__(self, spec: Weights, root: Path, threads: int) -> None:
        folder = root / spec.key
        for name, expected in (("model.onnx", spec.sha256), ("tokenizer.json", TOK_HASH)):
            if not (folder / name).exists() or file_hash(folder / name) != expected:
                raise ValueError(
                    f"Missing or incorrect {spec.key}/{name}. Run retail-search models."
                )
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(folder / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )

    def run(self, rows: list[Input], output: str) -> Vectors:
        batch = self.tokenizer.encode_batch(rows)
        feed = {
            "input_ids": np.asarray([e.ids for e in batch], dtype=np.int64),
            "attention_mask": np.asarray([e.attention_mask for e in batch], dtype=np.int64),
            "token_type_ids": np.asarray([e.type_ids for e in batch], dtype=np.int64),
        }
        return self.session.run([output], feed)[0]


class Models:
    def __init__(self, root: Path = MODEL_DIR) -> None:
        threads = int(os.environ.get("SEARCH_THREADS", "2"))
        if threads < 1:
            raise ValueError("SEARCH_THREADS must be positive")
        self.encoder = Transformer(BGE, root, threads)
        self.reranker = Transformer(MINILM, root, threads)

    def encode(self, passages: Sequence[str], batch_size: int = 16) -> Vectors:
        batches: list[Vectors] = []
        for start in range(0, len(passages), batch_size):
            rows: list[Input] = list(passages[start : start + batch_size])
            cls = self.encoder.run(rows, "last_hidden_state")[:, 0, :]
            norms = np.linalg.norm(cls, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or np.any(norms == 0):
                raise ValueError("Invalid embedding norm")
            batches.append(np.asarray(cls / norms, dtype=np.float32))
        return np.vstack(batches) if batches else np.empty((0, 384), dtype=np.float32)

    def query_vector(self, query: str) -> Vectors:
        return self.encode([PREFIX + query])[0]

    def pair_scores(self, query: str, passages: Sequence[str]) -> list[float]:
        if len(passages) > 30:
            raise ValueError("Maximum 30 fused candidates")
        if not passages:
            return []
        rows: list[Input] = [(query, text) for text in passages]
        logits = self.reranker.run(rows, "logits")
        if logits.shape != (len(passages), 1) or not np.isfinite(logits).all():
            raise ValueError("Invalid pair scores")
        return [float(v) for v in logits[:, 0]]
