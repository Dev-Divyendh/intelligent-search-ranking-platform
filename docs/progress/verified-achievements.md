# Verified achievements

| Measured achievement | Evidence |
| --- | --- |
| Rebuilt the same 504 products and 40 queries. The catalogue, qrels, query file, editorial card file and document vectors matched the original SHA-256 hashes after the workspace restarted. | [Data build](../evidence/data-build.txt) · [Experiment manifest](../evidence/opensearch/summary.json) · [Vectors](../evidence/embedding-build.txt) |
| Indexed 504 384-dimensional vectors and retrieved the requested SKU with BM25 and the product's own vector as its nearest neighbor. | [Index and first lookups](../evidence/index-and-slice.txt) |
| Measured all four modes against native OpenSearch and the independent rank-bm25 / NumPy backend. | [OpenSearch](../evidence/opensearch/comparison.csv) · [Local reference](../evidence/local/comparison.csv) |
| RRF achieved 0.9030 NDCG@10 and 0.9410 MRR. MiniLM reached 0.6513 P@10, with 237.45 ms additional warm median latency compared with RRF. | [Benchmark](../benchmark.md) · [Raw samples](../evidence/opensearch/latency-samples.csv) |
| Measured mean OpenSearch top-100 neighbor overlap of 99.56% against eligible exact cosine across 39 nonempty pools. | [Query-level audit](../evidence/opensearch/ann-audit.csv) |
| Validated an HTTP 200 for a filtered real reranked search and HTTP 422 for invalid input. | [HTTP smoke](../evidence/http-smoke.txt) · [Recorded response](../evidence/api-response.json) |
| Passed 63 tests with 94% line-and-branch coverage. Hand-calculated metric tests, cutoff/dedup tests, actual model ordering, leakage checks and index recovery are included. | [Full terminal gate](../evidence/quality/full-gate.txt) |

Hosted GitHub Actions also passed the complete quality workflow, including Docker Compose startup, real model inference, OpenSearch indexing and all 63 tests. [View run](https://github.com/Dev-Divyendh/intelligent-search-ranking-platform/actions/runs/47026963726).

All retrieval metrics refer to the original synthetic catalogue and fixed benchmark.
