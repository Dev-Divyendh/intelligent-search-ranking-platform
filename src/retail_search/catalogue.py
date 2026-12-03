from __future__ import annotations

import hashlib
import random
from pathlib import Path

from pydantic import Field, TypeAdapter

from .schema import Product, StrictModel

SEED = 1729
DATA = Path("data/v1")
ART = Path(".artifacts")


class Family(StrictModel):
    line: str
    kind: str
    base: float = Field(gt=0)
    description: str
    features: list[str] = Field(min_length=3, max_length=3)


class Department(StrictModel):
    code: str
    category: str
    brands: list[str] = Field(min_length=4, max_length=4)
    finishes: list[str] = Field(min_length=4, max_length=4)
    families: list[Family]


def ensure_unique(products: list[Product]) -> None:
    if not products or len({p.product_id for p in products}) != len(products):
        raise ValueError("Catalogue must be nonempty and IDs must be unique")


def generate(seed: int = SEED, specs: Path = Path("config/families.json")) -> list[Product]:
    rng = random.Random(seed)
    departments = TypeAdapter(list[Department]).validate_json(specs.read_bytes())
    products: list[Product] = []
    for dept in departments:
        for family_no, family in enumerate(dept.families, 1):
            for variant in range(12):
                tier, style = divmod(variant, 4)
                brand, finish = dept.brands[style], dept.finishes[style]
                feature = family.features[tier]
                price = round(
                    family.base * (1, 1.28, 1.62)[tier] + 0.7 * style + rng.uniform(-0.55, 0.55), 2
                )
                products.append(
                    Product(
                        product_id=f"{dept.code}-{family_no:02}-{variant + 1:02}",
                        title=f"{brand} {family.line} {family.kind} {feature} ({finish})",
                        brand=brand,
                        category=dept.category,
                        description=f"{family.description} This version includes {feature.lower()}.",
                        attributes={
                            "finish": finish,
                            "feature": feature,
                            "type": family.kind,
                            "line": family.line,
                        },
                        price=price,
                        rating=round(rng.uniform(3.3, 5), 1),
                        availability=rng.random() >= 0.18,
                    )
                )
    ensure_unique(products)
    return products


def catalogue_bytes(products: list[Product]) -> bytes:
    return ("\n".join(p.model_dump_json() for p in products) + "\n").encode()


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def load_products(path: Path = DATA / "products.jsonl") -> list[Product]:
    rows = [Product.model_validate_json(line) for line in path.read_bytes().splitlines()]
    ensure_unique(rows)
    return rows
