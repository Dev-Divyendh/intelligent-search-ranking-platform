# Results

**RRF led on NDCG@10 (0.9030), MRR (0.9410) and MAP (0.7000).** It also led on both recall cutoffs, both hit rates and NDCG@5. MiniLM led on Precision@5 and Precision@10. BM25 was fastest and ranked all four exact SKU targets first.

## Live OpenSearch 2.19.2

| System | P@5 | P@10 | R@5 | R@10 | Hit@5 | Hit@10 | MRR | MAP | NDCG@5 | NDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A · BM25 | 0.6513 | 0.5231 | 0.5286 | 0.6898 | 0.8718 | 0.8718 | 0.8115 | 0.6422 | 0.8024 | 0.8190 |
| B · Dense | 0.7077 | 0.6308 | 0.4237 | 0.6937 | 0.8974 | 0.9231 | 0.8712 | 0.6014 | 0.8014 | 0.8267 |
| C · RRF | 0.7590 | 0.6128 | 0.5699 | 0.7613 | 0.9744 | 0.9744 | 0.9410 | 0.7000 | 0.9061 | 0.9030 |
| D · RRF + MiniLM | 0.7641 | 0.6513 | 0.4759 | 0.6947 | 0.8718 | 0.8718 | 0.8513 | 0.6549 | 0.8150 | 0.8358 |

| System | Mean ms | P50 ms | P95 ms | Zero results | MRR at depth 100 | MAP at depth 100 |
| --- | --- | --- | --- | --- | --- | --- |
| A · BM25 | 4.56 | 4.19 | 7.77 | 5.0% | 0.8150 | 0.7824 |
| B · Dense | 16.96 | 16.52 | 21.49 | 2.5% | 0.8718 | 0.7791 |
| C · RRF | 22.30 | 21.26 | 31.62 | 2.5% | 0.9421 | 0.8715 |
| D · RRF + MiniLM | 244.67 | 258.72 | 349.32 | 2.5% | 0.8576 | 0.8173 |

The final gate ran on the official native Linux node. One complete warm-up pass covered 160 searches. Three measured passes produced 120 raw latency observations per arm, 480 total. One client interleaved queries and systems in a fixed shuffled order. The harness checks that their ranked IDs agree across repetitions and that every product in each ranking is eligible.

### Reranker decision

D raised P@10 from 0.6128 to 0.6513, while NDCG@10 fell by 0.0672 and MRR fell by 0.0897. Median latency went from 21.26 to 258.72 ms. Mean, median and P95 increases were 222.37, 237.45 and 317.70 ms respectively. Keep C as the default for this workload. D remains available to study intent-specific improvements.

| Comparison | Mean ΔNDCG@10 | Wins / ties / losses | 95% resampling interval |
| --- | --- | --- | --- |
| C · RRF − A · BM25 | 0.0840 | 13 / 20 / 6 | [0.0125, 0.1671] |
| C · RRF − B · Dense | 0.0763 | 20 / 11 / 8 | [-0.0302, 0.1891] |
| D · RRF + MiniLM − C · RRF | -0.0672 | 13 / 17 / 9 | [-0.1764, 0.0226] |

A is the lexical baseline, B the dense baseline, C the hybrid and D the reranked hybrid. The intervals use 10,000 paired resamples of the 39 answerable queries with seed 1729. They describe sensitivity to this sample's composition. D improved NDCG@10 on 13 queries and lost on nine, but some losses were large. Its paired interval includes zero. Templated data, one constructed intent distribution and related product variants limit further inference.

## Exact reference backend

| System | P@5 | P@10 | R@5 | R@10 | Hit@5 | Hit@10 | MRR | MAP | NDCG@5 | NDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A · BM25 | 0.6513 | 0.5231 | 0.5286 | 0.6898 | 0.8718 | 0.8718 | 0.8115 | 0.6422 | 0.8024 | 0.8190 |
| B · Dense | 0.7077 | 0.6308 | 0.4237 | 0.6937 | 0.8974 | 0.9231 | 0.8712 | 0.6014 | 0.8014 | 0.8267 |
| C · RRF | 0.7590 | 0.6128 | 0.5699 | 0.7613 | 0.9744 | 0.9744 | 0.9410 | 0.7000 | 0.9061 | 0.9030 |
| D · RRF + MiniLM | 0.7641 | 0.6513 | 0.4759 | 0.6947 | 0.8718 | 0.8718 | 0.8513 | 0.6549 | 0.8150 | 0.8358 |

| System | Mean ms | P50 ms | P95 ms | Zero results | MRR at depth 100 | MAP at depth 100 |
| --- | --- | --- | --- | --- | --- | --- |
| A · BM25 | 1.85 | 1.63 | 3.54 | 5.0% | 0.8150 | 0.7824 |
| B · Dense | 8.96 | 8.61 | 12.95 | 2.5% | 0.8718 | 0.7790 |
| C · RRF | 11.10 | 10.48 | 17.18 | 2.5% | 0.9421 | 0.8715 |
| D · RRF + MiniLM | 217.64 | 230.27 | 312.27 | 2.5% | 0.8576 | 0.8174 |

The numbers above came from separate executions using rank-bm25 and NumPy exact cosine. Both backends used the same BGE and MiniLM weights. Aggregate top-ten relevance matched here even though some ranked IDs and deeper rankings differed. OpenSearch had mean top-100 neighbor overlap of **99.56%** against exact cosine over 39 nonempty eligible pools. The denominator shrinks when fewer than 100 items qualify. This audit measures index agreement independently of editorial relevance.

## Metric contract

- Grades 2–3 count as binary hits. Grade 1 contributes to graded NDCG. Gain is `2^grade − 1` discounted by `log2(rank + 1)`. Ideal DCG ranks all eligible labels by descending grade.
- Precision@k divides by k even when fewer hits return. Recall divides by all eligible grade-2/3 products. Hit@k checks for at least one such SKU. Each answerable query carries the same weight.
- Primary MRR and MAP use the ten-slot response. RR is the reciprocal of the first relevant rank or zero. AP sums precision at relevant ranks and divides by all judged relevant products, including those missed. Additional MRR/MAP at common depth 100 are reported above. For this diagnostic, D keeps C's tail after rank 30 in its original order.
- The one intentionally impossible query is excluded from relevance averages. Zero-result rate and latency include all 40. Empty and irrelevant pages are different outcomes.
- The timer covers constructing SearchRequest with its structured filters through retrieval, any query embedding and reranking, and construction of hydrated result objects. App-to-OpenSearch round trips are included. Startup, document embedding, client-to-FastAPI HTTP and JSON serialization are excluded. The ONNX CPU provider uses two intra-op threads and one inter-op thread. No application query-embedding cache is enabled. OpenSearch request caching is disabled for search calls. Percentiles use NumPy linear interpolation.
- Host scheduling changes latency. Use the canonical samples from the final verified run for the reported times. Across the workspace restart the catalogue, qrels, query text, judgment cards and document embedding hashes reproduced exactly.

[OpenSearch CSV](evidence/opensearch/comparison.csv) · [Exact reference CSV](evidence/local/comparison.csv) · [All latency samples](evidence/opensearch/latency-samples.csv) · [Raw gate output](evidence/quality/full-gate.txt).
