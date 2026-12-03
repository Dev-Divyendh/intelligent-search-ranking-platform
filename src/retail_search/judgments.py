from __future__ import annotations

import csv
import io
from collections import Counter
from pathlib import Path

from pydantic import TypeAdapter

from .catalogue import DATA, catalogue_bytes, digest, generate
from .schema import Intent, Product


def load_queries(path: Path = DATA / "queries.jsonl") -> list[Intent]:
    rows = [Intent.model_validate_json(line) for line in path.read_bytes().splitlines()]
    if not rows or len({q.qid for q in rows}) != len(rows):
        raise ValueError("Empty or duplicate query set")
    return rows


def expand_cards(
    cases: list[Intent], products: list[Product], cards: dict[str, dict[str, list[str]]]
) -> str:
    ids = {p.product_id for p in products}
    if set(cards) != {q.qid for q in cases}:
        raise ValueError("Query IDs differ")
    out = io.StringIO(newline="")
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(["qid", "product_id", "grade"])
    for q in cases:
        marks: dict[str, int] = {}
        for grade, selected in cards[q.qid].items():
            if grade not in ("1", "2", "3"):
                raise ValueError("Invalid grade")
            for pid in selected:
                if pid not in ids or pid in marks:
                    raise ValueError(f"Unknown or duplicate SKU {q.qid}/{pid}")
                marks[pid] = int(grade)
        for p in products:
            writer.writerow(
                [q.qid, p.product_id, marks.get(p.product_id, 0) if q.filters.allows(p) else 0]
            )
    return out.getvalue()


def build_data() -> None:
    products = generate()
    raw = catalogue_bytes(products)
    cards = TypeAdapter(dict[str, dict[str, list[str]]]).validate_json(
        (DATA / "judgment-cards.json").read_bytes()
    )
    cases = load_queries()
    table = expand_cards(cases, products, cards)
    (DATA / "products.jsonl").write_bytes(raw)
    (DATA / "qrels.tsv").write_text(table)
    print(
        f"products={len(products)} queries={len(cases)} pairs={len(products) * len(cases)} catalogue_sha256={digest(raw)}"
    )
    print("grades", dict(Counter(row.split("\t")[-1] for row in table.splitlines()[1:])))


def load_qrels(path: Path = DATA / "qrels.tsv") -> dict[str, dict[str, int]]:
    labels: dict[str, dict[str, int]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            q, pid, g = row["qid"], row["product_id"], int(row["grade"])
            group = labels.setdefault(q, {})
            if g not in range(4) or pid in group:
                raise ValueError("Invalid qrel")
            group[pid] = g
    return labels
