from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import fmean

import numpy as np

RELEVANT = 2


def rr_ap(ids: Sequence[str], grades: dict[str, int]) -> tuple[float, float]:
    count = sum(g >= RELEVANT for g in grades.values())
    positives = 0
    first = area = 0.0
    for rank, pid in enumerate(ids, 1):
        if grades[pid] >= RELEVANT:
            positives += 1
            if first == 0:
                first = 1 / rank
            area += positives / rank
    return first, area / count if count else 0


def dcg(grades: Sequence[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def metrics(ids: Sequence[str], grades: dict[str, int]) -> dict[str, float]:
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate result ID")
    relevant = sum(g >= RELEVANT for g in grades.values())
    ideal = sorted(grades.values(), reverse=True)
    result: dict[str, float] = {}
    for k in (5, 10):
        selected = [grades[pid] for pid in ids[:k]]
        n = sum(g >= RELEVANT for g in selected)
        result[f"p{k}"] = n / k
        result[f"r{k}"] = n / relevant if relevant else 0
        result[f"hit{k}"] = float(n > 0)
        denominator = dcg(ideal[:k])
        result[f"ndcg{k}"] = dcg(selected) / denominator if denominator else 0
    result["mrr"], result["map"] = rr_ap(ids[:10], grades)
    result["mrr100"], result["map100"] = rr_ap(ids[:100], grades)
    result["zero"] = float(not ids)
    return result


def latency(samples: Sequence[float]) -> dict[str, float]:
    if not samples or any(not math.isfinite(t) or t < 0 for t in samples):
        raise ValueError("Invalid latency samples")
    return {
        "mean_ms": fmean(samples),
        "p50_ms": float(np.percentile(samples, 50, method="linear")),
        "p95_ms": float(np.percentile(samples, 95, method="linear")),
    }
