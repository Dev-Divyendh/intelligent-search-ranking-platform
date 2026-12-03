from math import log2

import pytest

from retail_search.evaluate import Row, summary
from retail_search.metrics import latency, metrics


def test_hand_calculated_all_metrics() -> None:
    labels = dict(zip("abcdefghijkz", [0, 2, 1, 3, 0, 0, 0, 0, 0, 2, 3, 2], strict=True))
    observed = metrics(list("abcdefghijk"), labels)
    gain5 = 3 / log2(3) + 1 / log2(4) + 7 / log2(5)
    ideal5 = 7 + 7 / log2(3) + 3 / log2(4) + 3 / log2(5) + 3 / log2(6)
    assert observed == pytest.approx(
        {
            "p5": 2 / 5,
            "p10": 3 / 10,
            "r5": 2 / 5,
            "r10": 3 / 5,
            "hit5": 1,
            "hit10": 1,
            "mrr": 1 / 2,
            "map": (1 / 2 + 2 / 4 + 3 / 10) / 5,
            "ndcg5": gain5 / ideal5,
            "ndcg10": (gain5 + 3 / log2(11)) / (ideal5 + 1 / log2(7)),
            "mrr100": 1 / 2,
            "map100": (1 / 2 + 2 / 4 + 3 / 10 + 4 / 11) / 5,
            "zero": 0,
        }
    )


def test_weak_grade_and_late_hit() -> None:
    r = metrics(list("abcdef"), dict(zip("abcdef", [1, 0, 0, 0, 0, 2], strict=True)))
    assert (r["hit5"], r["hit10"], r["mrr"]) == (0, 1, 1 / 6) and r["ndcg5"] > 0


def test_missing_and_duplicate() -> None:
    r = metrics([], {"a": 0})
    assert r["zero"] == 1 and all(v == 0 for k, v in r.items() if k != "zero")
    with pytest.raises(ValueError):
        metrics(["a", "a"], {"a": 3})


def test_latency() -> None:
    assert latency([1, 2, 3, 4, 10]) == pytest.approx({"mean_ms": 4, "p50_ms": 3, "p95_ms": 8.8})
    with pytest.raises(ValueError):
        latency([])
    with pytest.raises(ValueError):
        latency([-1])


def test_macro_zero_and_mean() -> None:
    rows: list[Row] = [
        {"relevant": 1, **metrics(["a"], {"a": 3})},
        {"relevant": 1, **metrics(["a", "b"], {"a": 0, "b": 2})},
        {"relevant": 0, **metrics([], {"a": 0})},
    ]
    r = summary(rows, [10, 20, 30])
    assert r["mrr"] == r["map"] == 0.75 and r["mean_ms"] == 20 and r["zero"] == pytest.approx(1 / 3)
