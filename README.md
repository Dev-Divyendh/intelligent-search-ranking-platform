# Intelligent Search and Ranking Platform

A local FastAPI product search service and a four-system ranking experiment. The catalogue contains 504 synthetic products. A fixed set of 40 shopping queries includes exact IDs, paraphrases, attributes and an impossible price filter.

**RRF is the default.** On this benchmark, it had the highest NDCG@10 (0.9030) and MRR (0.9410). MiniLM raised Precision@10 but pushed four exact SKU matches out of the served page. See the [comparison](docs/benchmark.md) and [query-level analysis](docs/error-analysis.md).

| File | What to look for |
| --- | --- |
| [Architecture](docs/architecture.md) | Model inputs, field boosts, filters, index mapping and inference |
| [Catalogue and qrels](data/v1/README.md) | Authoring assumptions and complete graded labels |
| [Benchmark](docs/benchmark.md) | All four systems on both backends, timings, metric definitions |
| [Interview brief](docs/interview.md) | Resume bullets, two explanations, questions and claim boundaries |
| [Progress](docs/progress/project-progress.md) and [verified achievements](docs/progress/verified-achievements.md) | Status and links to actual outputs |

## Reproduce

Clone the repository and enter the project directory.

```bash
git clone https://github.com/Dev-Divyendh/intelligent-search-ranking-platform.git
cd intelligent-search-ranking-platform
```

Use Python 3.12 and uv. First setup downloads the locked packages, tokenizers and approximately 224 MB of full-precision model weights. The caches and vectors are rebuildable under `.artifacts/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 SEARCH_THREADS=2 TOKENIZERS_PARALLELISM=false
uv sync --locked --dev --python 3.12
uv run --locked retail-search data
uv run --locked retail-search models
uv run --locked retail-search embed
```

**Start one OpenSearch node.** The verified route on Linux x86-64 is the official tar distribution. Open another terminal in the repository root and run `bash scripts/native-node.sh`. It downloads and checks the SHA-512 of OpenSearch 2.19.2 and starts a loopback node. Leave it running. Allow several GB for the archive and extracted runtime. With a functioning Docker daemon, the equivalent startup command is `docker compose up -d --wait`. Docker Compose startup and indexing also passed in the [hosted CI run](https://github.com/Dev-Divyendh/intelligent-search-ranking-platform/actions/runs/47026963726). The published relevance and latency benchmark used the native Linux node.

In the project terminal, wait for the node, index and run the quality gate:

```bash
curl -fsS 'http://127.0.0.1:9200/_cluster/health?wait_for_status=yellow&timeout=60s'
uv run --locked retail-search index
bash scripts/verify.sh opensearch runs/opensearch
uv run --locked retail-search query --backend opensearch --mode bm25 --limit 1 'CP-03-06'
SEARCH_BACKEND=opensearch uv run --locked uvicorn retail_search.api:app --host 127.0.0.1 --port 8000
```

`verify.sh` runs Ruff lint/format, strict Pyright, pytest with branch coverage, the evaluation command, paired query analysis, the exact-neighbor audit, Git's whitespace check and Git status. Reproduced benchmarks go to `runs/`. Published benchmark evidence is under `docs/evidence/`.

**Exact local reference.** After generating embeddings, this route needs no search server:

```bash
uv run --locked retail-search evaluate --backend local --repeats 3 --output runs/local
uv run --locked python scripts/compare_queries.py runs/local
SEARCH_BACKEND=local uv run --locked uvicorn retail_search.api:app --host 127.0.0.1 --port 8001
```

## Search

`POST /search` accepts `query`, `mode`, `filters` and `limit` (1–10). Modes are `bm25`, `dense`, `rrf` and `rerank`. Filters are category, brand, min_price, max_price and availability. Supply filter values explicitly. The API has no free-text price or stock constraint parser.

```bash
curl -sS http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"headphones for a commute","mode":"rerank","limit":3,"filters":{"brand":"Sonora","category":"headphones and audio","max_price":125,"availability":true}}'
```

The [recorded response](docs/evidence/api-response.json) includes scores, score type, branch ranks, candidate counts and product metadata. `GET /health` reports the initialized backend. `/docs` and `/openapi.json` expose the FastAPI contract. Invalid input yields HTTP 422. Incomplete upstream searches surface as 503.

## Evidence

The [hosted quality workflow](https://github.com/Dev-Divyendh/intelligent-search-ranking-platform/actions/runs/47026963726) passed lint, formatting, strict type checks, fixture regeneration, model inference, container startup, indexing and all 63 tests.

- [Primary metrics](docs/evidence/opensearch/summary.json), [per-query CSV](docs/evidence/opensearch/per-query.csv), [ranked hits](docs/evidence/opensearch/rankings.jsonl) and [raw latency samples](docs/evidence/opensearch/latency-samples.csv).
- [Exact reference metrics](docs/evidence/local/summary.json) and [ANN agreement audit](docs/evidence/opensearch/ann-audit.csv).
- [Server mapping](docs/evidence/live-mapping.json), [server settings](docs/evidence/live-settings.json), [build and first lookups](docs/evidence/index-and-slice.txt), [full gate transcript](docs/evidence/quality/full-gate.txt) and [final Git state](docs/evidence/quality/git.txt).

This project is a single-node MVP. The repository includes source, tests, deterministic fixtures, a locked environment and recorded benchmark evidence. Virtual environments, server binaries and downloaded model weights are excluded.
