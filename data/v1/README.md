# Retail benchmark v1

Seed 1729 controls prices, ratings and availability. Six departments each contain seven families, three feature tiers per family and four brand/finish combinations per tier. The 504 products, their specifications and their generator are included.

`queries.jsonl` contains 40 shopping requests with intent rationales and structured filters. `judgment-cards.json` lists actual SKU IDs grouped by query and nonzero grade. These judgments were chosen from product specifications before running the rankings. The rankers have no dependency on them. Unlisted IDs default to zero. The separate expander applies hard eligibility constraints and writes an explicit `qid, product_id, grade` row for every pair in `qrels.tsv`.

| Grade | Meaning | Pairs |
| --- | --- | ---: |
| 3 | Exact or highly relevant | 402 |
| 2 | Strong substitute | 83 |
| 1 | Weakly related | 184 |
| 0 | Irrelevant or ineligible | 19,491 |

The materialized qrels contain 20,160 pairs. Of these, 669 have a positive grade and 485 meet the binary relevance threshold of grade 2. Many variants share a family judgment. These are single-author synthetic intent cards, without independent assessors or user behavior data. Q39 deliberately has zero eligible products. Keep v1 immutable for comparisons and version future label changes separately.
