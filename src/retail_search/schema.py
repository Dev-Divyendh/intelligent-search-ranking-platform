from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=800)]
PID = Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}-[0-9]{2}-[0-9]{2}$")]
Mode = Literal["bm25", "dense", "rrf", "rerank"]
BackendName = Literal["local", "opensearch"]
MODES: tuple[Mode, ...] = ("bm25", "dense", "rrf", "rerank")


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Product(StrictModel):
    product_id: PID
    title: Text
    brand: Text
    category: Text
    description: Text
    attributes: dict[Text, Text] = Field(min_length=1)
    price: float = Field(gt=0)
    rating: float = Field(ge=1, le=5)
    availability: bool

    def passage(self) -> str:
        return f"{self.title}. {self.brand}. {self.category}. {self.description}"

    def attribute_text(self) -> str:
        return " ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(self.attributes.items()))


class Filters(StrictModel):
    category: Text | None = None
    brand: Text | None = None
    min_price: float | None = Field(default=None, ge=0)
    max_price: float | None = Field(default=None, ge=0)
    availability: bool | None = None

    @field_validator("category", "brand")
    @classmethod
    def lowercase(cls, v: str | None) -> str | None:
        return v.lower() if v is not None else None

    @model_validator(mode="after")
    def range_order(self) -> Self:
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError("min_price must be less than or equal to max_price")
        return self

    def allows(self, p: Product) -> bool:
        return (
            (self.category is None or p.category.lower() == self.category)
            and (self.brand is None or p.brand.lower() == self.brand)
            and (self.min_price is None or p.price >= self.min_price)
            and (self.max_price is None or p.price <= self.max_price)
            and (self.availability is None or p.availability == self.availability)
        )


class SearchRequest(StrictModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
    filters: Filters = Field(default_factory=Filters)
    mode: Mode = "rrf"
    limit: int = Field(default=10, ge=1, le=10)


class Intent(StrictModel):
    qid: str
    group: Literal[
        "identifier",
        "exact_title",
        "lexical",
        "paraphrase",
        "attribute",
        "category_brand",
        "ambiguous",
        "filter",
    ]
    query: str
    filters: Filters = Field(default_factory=Filters)
    rationale: str


class Hit(StrictModel):
    rank: int
    product: Product
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None


class SearchResponse(StrictModel):
    backend: BackendName
    mode: Mode
    score_kind: str
    candidate_counts: dict[str, int]
    hits: list[Hit]
