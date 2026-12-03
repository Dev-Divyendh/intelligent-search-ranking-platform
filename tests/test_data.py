from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from retail_search.catalogue import (
    DATA,
    SEED,
    catalogue_bytes,
    ensure_unique,
    generate,
    load_products,
)
from retail_search.judgments import expand_cards, load_qrels, load_queries
from retail_search.schema import Filters, Product


def test_determinism(products: list[Product]) -> None:
    assert catalogue_bytes(generate()) == (DATA / "products.jsonl").read_bytes()
    other = generate(SEED + 1)
    assert [p.product_id for p in other] == [p.product_id for p in products]
    assert catalogue_bytes(other) != catalogue_bytes(products)
    assert len(products) == len({p.title for p in products}) == 504
    assert len({p.category for p in products}) == 6


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("price", -1),
        ("price", float("nan")),
        ("rating", 6),
        ("availability", "true"),
        ("title", " "),
        ("attributes", {}),
        ("product_id", "bad"),
    ],
)
def test_product_fields(products: list[Product], key: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Product.model_validate({**products[0].model_dump(), key: value})


def test_nonempty_unique(products: list[Product]) -> None:
    with pytest.raises(ValueError):
        ensure_unique([products[0]] * 2)
    with pytest.raises(ValueError):
        ensure_unique([])


def test_qrels_review_grid(products: list[Product]) -> None:
    qs = load_queries()
    labels = load_qrels()
    cards = TypeAdapter(dict[str, dict[str, list[str]]]).validate_json(
        (DATA / "judgment-cards.json").read_bytes()
    )
    assert expand_cards(qs, products, cards) == (DATA / "qrels.tsv").read_text()
    assert (
        len(qs) == 40
        and len({q.group for q in qs}) == 8
        and sum(map(len, labels.values())) == 20160
    )
    assert all(set(labels[q.qid]) == {p.product_id for p in products} for q in qs)
    assert all(
        not labels[q.qid][p.product_id] for q in qs for p in products if not q.filters.allows(p)
    )
    assert {pid for pid, g in labels["q01"].items() if g} == {"CP-03-06"}
    assert not any(labels["q39"].values())


@pytest.mark.parametrize("bad", ["unknown", "duplicate", "invalid-grade", "missing-query"])
def test_invalid_card(bad: str, products: list[Product]) -> None:
    pid = products[0].product_id
    card = {"q01": {"3": [pid]}}
    if bad == "unknown":
        card["q01"]["3"] = ["XX-99-99"]
    elif bad == "duplicate":
        card["q01"]["2"] = [pid]
    elif bad == "invalid-grade":
        card["q01"]["4"] = [pid]
    else:
        card.clear()
    with pytest.raises(ValueError):
        expand_cards(load_queries()[:1], products, card)


def test_duplicate_label(tmp_path: Path) -> None:
    path = tmp_path / "qrels.tsv"
    path.write_text("qid\tproduct_id\tgrade\na\tb\t3\na\tb\t1\n")
    with pytest.raises(ValueError):
        load_qrels(path)


def test_empty_inputs(tmp_path: Path) -> None:
    path = tmp_path / "empty"
    path.write_text("")
    with pytest.raises(ValueError):
        load_products(path)
    with pytest.raises(ValueError):
        load_queries(path)


def test_filter_range(products: list[Product]) -> None:
    p = next(p for p in products if not p.availability)
    assert Filters(
        min_price=p.price,
        max_price=p.price,
        brand=p.brand.upper(),
        category=p.category.upper(),
        availability=False,
    ).allows(p)
    assert not Filters(availability=True).allows(p)
    assert not Filters(min_price=p.price + 0.01).allows(p)
    assert not Filters(brand="missing").allows(p)
    with pytest.raises(ValidationError):
        Filters(min_price=9, max_price=3)
