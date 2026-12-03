from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import pytest

import retail_search.evaluate as bench
from retail_search import cli
from retail_search.catalogue import DATA
from retail_search.judgments import load_qrels, load_queries
from retail_search.opensearch_backend import OSBackend
from retail_search.pipeline import Pipeline


@pytest.mark.models
def test_benchmark_outputs(
    local: Pipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = [q for q in load_queries() if q.qid in ("q01", "q15", "q39")]
    labels = {k: v for k, v in load_qrels().items() if k in {q.qid for q in cases}}
    monkeypatch.setattr(bench, "load_queries", lambda: cases)
    monkeypatch.setattr(bench, "load_qrels", lambda: labels)
    bench.evaluate(local, tmp_path, 2)
    meta = json.loads((tmp_path / "summary.json").read_text())
    assert (
        meta["queries"],
        meta["answerable"],
        meta["judgment_pairs"],
        meta["samples_per_mode"],
    ) == (3, 2, 1512, 6)
    with (tmp_path / "comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and all(float(r["zero"]) >= 1 / 3 for r in rows)
    assert len((tmp_path / "latency-samples.csv").read_text().splitlines()) == 25
    assert len((tmp_path / "rankings.jsonl").read_text().splitlines()) == 12
    with pytest.raises(ValueError):
        bench.evaluate(local, tmp_path, 0)
    labels["q01"].pop("CP-03-06")
    with pytest.raises(ValueError, match="every pair"):
        bench.evaluate(local, tmp_path, 1)


@pytest.mark.models
def test_cli_query(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "retail-search",
            "query",
            "--backend",
            "local",
            "--mode",
            "bm25",
            "CP-03-06",
            "--limit",
            "1",
        ],
    )
    cli.main()
    assert json.loads(capsys.readouterr().out)["hits"][0]["product"]["product_id"] == "CP-03-06"


@pytest.mark.opensearch
def test_cli_index_reuses_snapshot(
    live: Pipeline, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert isinstance(live.backend, OSBackend)
    c, idx = live.backend.conn, live.backend.index

    def writes() -> int:
        return int(
            c.indices.stats(index=idx, metric="indexing")["_all"]["primaries"]["indexing"][
                "index_total"
            ]
        )

    before = writes()
    monkeypatch.setattr(sys, "argv", ["retail-search", "index"])
    cli.main()
    assert "count=504" in capsys.readouterr().out and writes() == before


def test_cli_data_from_empty_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    previous = {p: (DATA / p).read_bytes() for p in ("products.jsonl", "qrels.tsv")}
    shutil.copytree("config", tmp_path / "config")
    target = tmp_path / DATA
    target.mkdir(parents=True)
    for source in ("queries.jsonl", "judgment-cards.json"):
        shutil.copy(DATA / source, target / source)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["retail-search", "data"])
    cli.main()
    for n, raw in previous.items():
        assert (target / n).read_bytes() == raw
