# Project progress

| Deliverable | Status | Evidence |
| --- | --- | --- |
| Separate repository and locked Python 3.12 environment | Implemented and verified | `environment.txt` and Git state under [evidence](../evidence/) |
| Deterministic generator, schemas, 504 products and 40 curated queries | Implemented and verified | [Data build](../evidence/data-build.txt) and byte-for-byte regeneration tests |
| Authored editorial cards and complete graded qrels | Implemented and verified | [Versioned data](../../data/v1/README.md), 20,160 explicit pair grades |
| BGE document embeddings and pinned MiniLM inference | Implemented and verified | [Weight checks](../evidence/models.txt), [embedding manifest](../evidence/embedding-build.txt) and model tests |
| OpenSearch mapping, indexing, BM25 and HNSW | Implemented and verified | [Live OpenSearch 2.19.2](../evidence/node-info.json), [mapping](../evidence/live-mapping.json), [first lookups](../evidence/index-and-slice.txt) |
| RRF, bounded reranker, hard filters and FastAPI | Implemented and verified | [Live HTTP smoke](../evidence/http-smoke.txt), trace metadata and end-to-end tests |
| Four primary experiments and exact reference experiments | Implemented and verified | [Benchmark](../benchmark.md), raw rankings, latency samples and query breakdowns |
| Ruff, strict Pyright, pytest coverage and Git checks | Implemented and verified | [Final gate](../evidence/quality/full-gate.txt), [Git checks](../evidence/quality/git.txt) |
| Docker Compose configuration | Implemented and verified | Standalone Compose v2.39.4 accepted the file, exit 0 |
| Containerized launch | Deferred | [Compose startup attempt](../evidence/compose.txt) was blocked at the daemon socket. Native OpenSearch served the measured experiment. |
| GitHub Actions workflow | Implemented but not verified | [Workflow](../../.github/workflows/quality.yml) prepared. No hosted run was launched. |
| Independent assessors and production load trials | Planned | [Follow-up experiments](../interview.md) |
| GitHub publication | Planned | User authorized publication to Dev-Divyendh/intelligent-search-ranking-platform. Historical Git logs in the evidence directory describe the original verification run. |
