from __future__ import annotations

import csv
import json
import os
import platform
import random
from collections import defaultdict
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns

from .catalogue import DATA, SEED, digest, load_products
from .judgments import load_qrels, load_queries
from .metrics import RELEVANT, latency, metrics
from .models import BGE, MINILM, Models
from .offline import load_vectors
from .opensearch_backend import OSBackend, client
from .pipeline import Pipeline
from .retrieval import BRANCH_DEPTH, RERANK_DEPTH, LocalBackend
from .schema import MODES, Intent, Mode, SearchRequest

type Row = dict[str, str | int | float]
QUALITY = (
    "p5",
    "p10",
    "r5",
    "r10",
    "hit5",
    "hit10",
    "mrr",
    "map",
    "ndcg5",
    "ndcg10",
    "mrr100",
    "map100",
)


def write_csv(path: Path, rows: Sequence[Row]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def summary(rows: list[Row], times: Sequence[float]) -> dict[str, float]:
    judged = [r for r in rows if int(r["relevant"]) > 0]
    result = {k: fmean(float(r[k]) for r in judged) for k in QUALITY} if judged else {}
    return {**result, **latency(times), "zero": fmean(float(r["zero"]) for r in rows)}


def evaluate(engine: Pipeline, output: Path, repeats: int = 3) -> None:
    if repeats < 1:
        raise ValueError("Expected at least one measured pass")
    cases, labels = load_queries(), load_qrels()
    if set(labels) != {q.qid for q in cases} or any(
        set(g) != set(engine.products) for g in labels.values()
    ):
        raise ValueError("Need a grade for every pair")
    for q in cases:
        if any(g and not q.filters.allows(engine.products[p]) for p, g in labels[q.qid].items()):
            raise ValueError("Ineligible positive qrel")
    rng = random.Random(SEED)
    jobs: list[tuple[Intent, Mode]] = [(q, m) for q in cases for m in MODES]
    output.mkdir(parents=True, exist_ok=True)
    rows: dict[tuple[str, Mode], Row] = {}
    signatures: dict[tuple[str, Mode], tuple[str, ...]] = {}
    samples: list[Row] = []
    times: dict[tuple[str, Mode], list[float]] = defaultdict(list)
    with (output / "rankings.jsonl").open("w") as ranks:
        for trial in range(repeats + 1):
            rng.shuffle(jobs)
            for q, mode in jobs:
                tick = perf_counter_ns()
                resp, trace = engine.run(SearchRequest(query=q.query, filters=q.filters, mode=mode))
                elapsed = (perf_counter_ns() - tick) / 1e6
                if trial == 0:
                    continue
                key = q.qid, mode
                times[key].append(elapsed)
                samples.append({"trial": trial, "qid": q.qid, "mode": mode, "ms": elapsed})
                if any(not q.filters.allows(engine.products[p]) for p in trace.order):
                    raise AssertionError(f"Filter leak in {key}")
                signature = tuple(trace.order[:100])
                if key in signatures and signatures[key] != signature:
                    raise AssertionError(f"Unstable ranking for {key}")
                signatures[key] = signature
                if trial != 1:
                    continue
                grades = labels[q.qid]
                relevant = {p for p, g in grades.items() if g >= RELEVANT}
                head = {h.pid for h in trace.fused[:RERANK_DEPTH]}
                rows[key] = {
                    "qid": q.qid,
                    "group": q.group,
                    "query": q.query,
                    "mode": mode,
                    "relevant": len(relevant),
                    "eligible": sum(q.filters.allows(p) for p in engine.products.values()),
                    "returned": len(resp.hits),
                    "first_relevant": next(
                        (i for i, p in enumerate(trace.order, 1) if p in relevant), 0
                    ),
                    "top1": trace.order[0] if trace.order else "",
                    "fused30_relevant": len(head & relevant),
                    **metrics(trace.order, grades),
                }
                ranks.write(
                    json.dumps(
                        {
                            "qid": q.qid,
                            "mode": mode,
                            "filters": q.filters.model_dump(exclude_none=True),
                            "counts": resp.candidate_counts,
                            "order_at_100": signature,
                            "hits": [
                                {
                                    "pid": h.product.product_id,
                                    "grade": grades[h.product.product_id],
                                    "score": h.score,
                                    "bm25_rank": h.bm25_rank,
                                    "dense_rank": h.dense_rank,
                                    "rrf_score": h.rrf_score,
                                }
                                for h in resp.hits
                            ],
                        }
                    )
                    + "\n"
                )
            label = "warm-up" if trial == 0 else f"measured pass {trial}"
            print(f"{engine.backend.name} {label}: {len(jobs)} searches", flush=True)
    details = [{**row, **latency(times[k])} for k, row in sorted(rows.items())]
    write_csv(output / "per-query.csv", details)
    write_csv(output / "latency-samples.csv", samples)
    comparisons: dict[str, dict[str, float]] = {}
    groups: list[Row] = []
    for mode in MODES:
        subset = [r for r in details if r["mode"] == mode]
        comparisons[mode] = summary(subset, [float(s["ms"]) for s in samples if s["mode"] == mode])
        for group in sorted({q.group for q in cases}):
            selected = [r for r in subset if r["group"] == group]
            qids = {r["qid"] for r in selected}
            groups.append(
                {
                    "group": group,
                    "mode": mode,
                    "queries": len(qids),
                    **summary(
                        selected,
                        [float(s["ms"]) for s in samples if s["mode"] == mode and s["qid"] in qids],
                    ),
                }
            )
    write_csv(output / "comparison.csv", [{"mode": m, **comparisons[m]} for m in MODES])
    write_csv(output / "by-group.csv", groups)
    meta = {
        "backend": engine.backend.name,
        "products": len(engine.products),
        "queries": len(cases),
        "answerable": sum(
            any(g >= RELEVANT for g in grades.values()) for grades in labels.values()
        ),
        "judgment_pairs": sum(map(len, labels.values())),
        "binary_min_grade": RELEVANT,
        "warmup_passes": 1,
        "measured_passes": repeats,
        "samples_per_mode": len(cases) * repeats,
        "clock": "perf_counter_ns; request construction through hydrated results; excludes HTTP and JSON serialization",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "threads": {
            k: os.environ.get(k, d)
            for k, d in (
                ("OPENBLAS_NUM_THREADS", "runtime default"),
                ("SEARCH_THREADS", "2"),
                ("OMP_NUM_THREADS", "runtime default"),
            )
        },
        "models": {s.repo: s.revision for s in (BGE, MINILM)},
        "versions": {
            p: version(p)
            for p in (
                "numpy",
                "onnxruntime",
                "opensearch-py",
                "rank-bm25",
                "tokenizers",
                "fastapi",
                "pydantic",
            )
        },
        "sha256": {
            n: digest((DATA / n).read_bytes())
            for n in ("products.jsonl", "queries.jsonl", "qrels.tsv", "judgment-cards.json")
        },
        "metrics": comparisons,
    }
    (output / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    print((output / "comparison.csv").read_text(), end="")


def audit(output: Path) -> None:
    products = load_products()
    meta, vectors = load_vectors(products)
    c = client()
    try:
        ann, exact = OSBackend(c, meta), LocalBackend(products, vectors)
        models = Models()
        rows: list[Row] = []
        for q in load_queries():
            vec = models.query_vector(q.query)
            near = {h.pid for h in exact.dense(vec, q.filters, BRANCH_DEPTH)}
            got = {h.pid for h in ann.dense(vec, q.filters, BRANCH_DEPTH)}
            rows.append(
                {
                    "qid": q.qid,
                    "exact_count": len(near),
                    "knn_count": len(got),
                    "intersection": len(near & got),
                    "overlap": len(near & got) / len(near) if near else 0,
                }
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(output, rows)
        values = [float(r["overlap"]) for r in rows if r["exact_count"]]
        print(f"top-100 neighbor overlap={fmean(values):.6f} nonempty queries={len(values)}")
    finally:
        c.close()
