"""Summarize paired differences without counting repeated latency trials as queries."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from retail_search.catalogue import SEED
from retail_search.evaluate import Row, write_csv
from retail_search.schema import MODES


def compare(path: Path) -> None:
    with (path / "per-query.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = {(r["qid"], r["mode"]): r for r in rows}
    ids = sorted({r["qid"] for r in rows})
    answerable = [q for q in ids if int(data[q, "bm25"]["relevant"]) > 0]
    joined: list[Row] = []
    for q in ids:
        first = data[q, "bm25"]
        row: Row = {k: first[k] for k in ("qid", "group", "query", "eligible", "relevant")}
        for mode in MODES:
            for k in ("ndcg10", "first_relevant", "top1"):
                row[f"{mode}_{k}"] = data[q, mode][k]
        joined.append(row)
    write_csv(path / "query-comparison.csv", joined)
    rng = np.random.default_rng(SEED)
    ix = rng.integers(0, len(answerable), size=(10000, len(answerable)))
    pairs: list[Row] = []
    for system, reference in (("rrf", "bm25"), ("rrf", "dense"), ("rerank", "rrf")):
        for metric in ("ndcg10", "mrr", "p10"):
            delta = np.array(
                [
                    float(data[q, system][metric]) - float(data[q, reference][metric])
                    for q in answerable
                ]
            )
            lo, hi = np.percentile(delta[ix].mean(axis=1), [2.5, 97.5])
            pairs.append(
                {
                    "system": system,
                    "reference": reference,
                    "metric": metric,
                    "queries": len(delta),
                    "mean_delta": float(delta.mean()),
                    "wins": int((delta > 1e-12).sum()),
                    "ties": int((np.abs(delta) <= 1e-12).sum()),
                    "losses": int((delta < -1e-12).sum()),
                    "bootstrap_low": float(lo),
                    "bootstrap_high": float(hi),
                }
            )
    write_csv(path / "paired.csv", pairs)
    print((path / "paired.csv").read_text(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    compare(parser.parse_args().directory)
