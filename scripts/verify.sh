#!/usr/bin/env bash
set -euo pipefail
backend=${1:-opensearch}
output=${2:-runs/$backend}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 SEARCH_THREADS=2 TOKENIZERS_PARALLELISM=false
case "$backend" in
  opensearch) export SEARCH_LIVE_TESTS=1 ;;
  local) export SEARCH_LIVE_TESTS=0 ;;
  *) echo "Expected opensearch or local" >&2; exit 2 ;;
esac
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
uv run --locked pytest --cov=retail_search --cov-report=term-missing --cov-report=json:.artifacts/coverage.json
uv run --locked retail-search evaluate --backend "$backend" --repeats 3 --output "$output"
uv run --locked python scripts/compare_queries.py "$output"
if [[ "$backend" == opensearch ]]; then uv run --locked retail-search audit --output "$output/ann-audit.csv"; fi
git diff --check
git status --short --branch
