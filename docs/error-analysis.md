# Query-level error analysis

## NDCG@10 by primary intent

| Intent | Queries | BM25 | Dense | RRF | Reranked |
| --- | --- | --- | --- | --- | --- |
| ambiguous | 4 | 0.8591 | 0.9909 | 0.9817 | 1.0000 |
| attribute | 5 | 0.9779 | 0.9450 | 0.9708 | 0.9917 |
| category_brand | 3 | 0.9692 | 0.9946 | 1.0000 | 0.9817 |
| exact_title | 4 | 0.9716 | 0.8147 | 0.9048 | 0.9135 |
| filter | 7 | 0.9348 | 0.8882 | 0.9586 | 0.9302 |
| identifier | 4 | 1.0000 | 0.0833 | 0.9077 | 0.0000 |
| lexical | 5 | 0.9859 | 0.9859 | 0.9861 | 0.9929 |
| paraphrase | 8 | 0.2853 | 0.8398 | 0.6880 | 0.8116 |

Seven filter requests include one impossible request. Six contribute to that group's relevance average.

| Query | Observed output | What it reveals |
| --- | --- | --- |
| q01–q04, SKU identifiers | BM25 returned all four exact SKUs first. RRF put three first and one second. MiniLM placed the requested SKUs at ranks 26, 27, 21 and 21. | Candidate generation found all four. The cross-encoder passage omits SKU, a plausible reason for the final-stage failures. |
| q02, au-04-01 | The only lexical match was absent from the dense top 100. Both branch leaders had RRF score 1/61. The SKU tie-break put AU-02-03 before AU-04-01. | Exact identifier routing is a concrete next experiment. |
| q15, preserve yesterday's dinner | BM25 returned zero hits. Dense and RRF put a relevant food container first. Reranking raised NDCG@10 from 0.7728 to 1.0000. | Semantic retrieval found a product type through its function. |
| q17, sleep out of the rain | Dense returned tents in all ten slots. RRF's first tent was rank 25 and six relevant tents reached its first 30. MiniLM's first tent moved up to 13, still outside the served page. | Jackets and pads matched parts of the request. The reranker had reachable tents but preferred sleeping pads. |
| q23, 300 lumen headlamp | RRF scored 0.9306 NDCG@10 and MiniLM scored 0.9987. | Keeping the numeric feature in the passage helped on this request. |
| q29, notebook | Every arm scored 1.0000 NDCG@10 but all ten results belonged to OF-01 paper notebooks. The rubric also accepts laptop computers. | A graded ranking metric can miss a failure to cover multiple senses. |
| q35, carry water on a hike | The outdoors, price and stock constraints held. RRF returned a bottle first and scored 1.0000 NDCG@10. MiniLM put the first strong match fifth and scored 0.5815. | A reservoir-compatible pack is eligible but a weak substitute for a bottle. |
| q39, outdoors tent under $1 | The eligible pool was empty and all four systems returned zero results. | This is a correct empty response. |

[Every query side by side](evidence/opensearch/query-comparison.csv) · [First relevant rank and fused top-30 coverage](evidence/opensearch/per-query.csv) · [Raw scored hits](evidence/opensearch/rankings.jsonl).
