# Architecture

## Offline index

The generator builds 42 authored product families in a stable order. Each has 12 variants. Strict Pydantic models validate fields and numeric ranges. Duplicate product IDs fail the build.

The BGE document input contains the title, brand, category, concise description, SKU and searchable attributes. The query encoder applies BGE's English retrieval instruction only to query text. The pinned full-precision ONNX graph returns token states. The encoder takes the first token, L2-normalizes its 384 floats and verifies the shape and row norms. Maximum input length is 256 tokens. Products are encoded once in batches of 16.

The offline build writes a content-addressed NumPy array and atomically replaces the manifest. The manifest binds the catalogue checksum, model revision, encoding recipe and vector checksum. OpenSearch bulk indexing uses deterministic document IDs in batches of 128 and checks every bulk response. It explicitly refreshes, verifies the mapping metadata and checks the document count. Rebuilding a complete matching snapshot performs no new writes. A failed matching snapshot can resume. One offline writer is assumed.

## Online path

```mermaid
flowchart TD
    Q["Validated query and filters"] --> L["BM25 top 100"]
    Q --> B["Encode BGE query"]
    B --> V["Filtered vector search top 100"]
    L --> F["RRF by SKU"]
    V --> F
    F --> C["Select output mode"]
    C -->|rerank| R["Score up to 30 pairs"]
    C -->|rrf| O["Return up to 10 hits"]
    R --> O
```

A and B expose either retrieval branch alone. C fuses both. D reranks the first 30 fused IDs. The branches execute sequentially in this MVP. The graph represents their data dependencies.

| Field | Actual OpenSearch type | Role |
| --- | --- | --- |
| product_id | Lowercase-normalized keyword | Exact SKU term boost 35. Original ID is the document ID |
| title | Analyzed text plus normalized keyword | BM25 boost 5, exact-title term boost 12 |
| brand, category | Analyzed text plus normalized keyword | Text boost 2 and exact eligibility filters |
| description | Analyzed text | Text boost 1 |
| attributes | Strict object with keyword finish, feature, type and line | Product metadata |
| attribute_text | Analyzed text | Searchable attribute keys and values, boost 2 |
| price | scaled_float, scale 100 | Inclusive USD bounds |
| rating | float | Returned metadata |
| availability | boolean | Both true and false supported |
| embedding | 384-dimensional knn_vector | Lucene HNSW, cosinesimil, M=16, ef_construction=128 |

The standard tokenizer feeds lowercase, ASCII folding and stopword filters. The lexical branch combines a most-fields BM25 query and the two exact-term boosts. Each result must match a scoring clause. Numeric price and availability only affect eligibility. The snapshot has one shard and zero replicas. See the [portable index definition](../config/index.json), [actual mapping](evidence/live-mapping.json) and [live settings](evidence/live-settings.json).

Category, brand, price and stock constraints enter BM25's bool.filter and the vector query's k-NN filter. The exact backend selects eligible rows before producing its top lists. The orchestrator checks eligibility again, deduplicates each branch and fuses by SKU. Tests inject ineligible candidates and check for leaks both before and after reranking.

For each SKU, RRF sums `1 / (60 + one_based_rank)` at its first occurrence per branch. An absent document contributes zero. Ties break by SKU. MiniLM receives jointly tokenized pairs of query and product passage consisting of title, brand, category and concise description. The SKU is absent. A stable sort orders its logits, preserving fused order on ties. Only candidates in the fused top 30 can be returned by D.

The API labels lexical scores, engine k-NN scores, exact cosine scores, RRF sums and raw pair logits. Their magnitudes are meaningful only within the scoring system that generated them.

## Execution details

Both official model exports ran on ONNX Runtime's CPU provider with two intra-op threads and one inter-op thread. SHA-256 checks cover both ONNX graphs and both tokenizer files. The independent reference uses rank-bm25 BM25Okapi per field plus exact-match bonuses and NumPy exact cosine. OpenSearch was exercised through opensearch-py on its official Linux release, including Lucene k-NN queries. Small filtered pools can lead Lucene to use exact comparisons internally.

[OpenSearch filtered k-NN documentation](https://docs.opensearch.org/2.19/vector-search/filter-search-knn/efficient-knn-filtering/) · [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5) · [MiniLM model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2).
