# Interview brief

## Three resume bullets

- Built a FastAPI product search service over 504 synthetic SKUs using OpenSearch BM25, 384-dimensional BGE embeddings, HNSW and metadata filters. Verified all four ranking modes with 63 passing tests and 94% coverage.
- Evaluated lexical, dense, RRF and cross-encoder search on 40 curated queries with graded SKU judgments. RRF raised NDCG@10 from 0.8190 for BM25 to 0.9030 on the 39 answerable queries.
- Benchmarked MiniLM reranking on at most 30 fused candidates. It raised Precision@10 from 0.6128 to 0.6513 but added 237.45 ms to median search latency and reduced MRR from 0.9410 to 0.8513, supporting RRF as the default.

## 30-second explanation

“I built retail search so I could measure when semantic models earn their cost. On 504 products, I compared keyword search, dense retrieval, rank fusion and a cross-encoder. I defined 40 queries with explicit SKU judgments before ranking them. Fusion gave the best overall ordering. The cross-encoder improved precision on average, but it pushed every exact identifier off the first page and added about 237 milliseconds to median latency. I kept fusion as the default.”

## Two-minute technical explanation

“I started with two shopping behaviors. Someone pasting a SKU expects one exact product. Someone asking how to keep yesterday's dinner fresh may never use the words ‘food storage container.’ I created examples of both, plus feature, brand, department, ambiguous and filtered searches. For each intent I recorded the acceptable SKU variants on a zero-to-three scale. That let me compare results without defining relevance from my own rankers.

“Offline, I generated and validated 504 products with a fixed seed, embedded them with BGE, normalized the 384-dimensional vectors and indexed them in OpenSearch. At request time, BM25 searches boosted fields and exact terms. The other branch searches a cosine HNSW index. Both enforce price, brand, category and stock constraints before returning up to 100 candidates. I fuse those rankings by adding reciprocal ranks with a constant of 60.

“For the fourth experiment I fed only the best 30 fused candidates to MiniLM. It reads the query and each product description, title, brand and category together. I returned the top ten and measured quality and elapsed time over repeated warm searches.

“Fusion reached 0.903 NDCG@10 and 0.941 MRR. MiniLM improved precision but lost all four SKU lookups from the served page. The correct products were in its candidate pool, and the passage lacked the identifier. That helped me locate the failure. I would test an exact-SKU route and selective reranking on a fresh query set before changing the default.”

## Likely interview questions

| Question | Answer |
| --- | --- |
| Why both BM25 and a dense encoder? | BM25 ranked all four exact identifiers first. BM25 returned nothing for the leftover-food query, while dense retrieval found a storage container at rank 1. Each branch covered a demonstrated weakness of the other. |
| Why use RRF and 60? | BM25 and engine vector scores have different scales. RRF uses one-based rank and adds 1/(60+r) for each contributing branch. Sixty was fixed for v1. Tune it, candidate depth and weights on a separate development set. |
| How do filters stay hard? | The same constraints enter BM25 bool.filter and the vector k-NN filter. The orchestrator checks eligibility again. MiniLM receives passages only for the surviving fused IDs and can only reorder them. |
| Why only 30 pairs? | Document embeddings can be reused. A cross-encoder must run jointly on each query-product pair. Thirty caps that online work and also limits recoverable products. The number is a design choice awaiting a depth sweep. |
| How were the labels made? | I specified shopping intent and explicit SKU lists before running the rankers, using family and variant specifications. The independent expander writes all pair grades, defaults unlisted SKUs to zero and applies the eligibility rules. There were no independent human assessors. |
| Why report NDCG as well as MRR? | NDCG rewards a highly relevant product above a weak substitute. MRR captures how far a shopper must scan for the first strong match. Precision does not distinguish the order of strong hits within the cutoff. |
| How did you check ANN correctness? | Using the same unit vectors and filters, I compared the OpenSearch top-100 IDs to NumPy's exact cosine results. The mean overlap over 39 nonempty pools was 99.56%. Relevance was assessed separately. |
| Did the reranker fail everywhere? | It raised NDCG@10 on 13 answerable queries, tied on 17, and lowered it on nine. Large losses, especially IDs, outweighed the gains. It also added CPU latency. |
| What does the latency include? | A serial, warm service invocation including retrieval, model inference and hydrated hits. It excludes client HTTP and JSON serialization. There were 120 timed observations per arm. |
| How is this relevant to RAG evaluation? | This project isolates the retrieval and ranking stage. The benchmark measures which products were surfaced and in what order. Generated-answer groundedness and agent completion require separate downstream evaluation. |

## Claim boundaries and production follow-up

Use synthetic/offline qualifiers. Evidence supports a local native OpenSearch node, pinned model inference, a tested FastAPI service, the exact reference backend and the reported benchmark. Avoid claims of production volume, real customers, revenue, cloud deployment, successful Docker/GitHub Actions execution, independent manual annotation of 20,160 pairs, an LLM answer generator or general ranking superiority. The project did not fine-tune either model.

Before production, obtain real and separately held-out shopping intents, use multiple assessors, test SKU routing, brand/attribute extraction, variant diversity and selective reranking. Measure larger indexes, hard filter selectivity, concurrent HTTP load and cold starts. Add coordinated incremental inventory updates, replica/failover tests, authentication, monitoring and a controlled online experiment.
