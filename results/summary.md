| Setup | Recall@5 | MRR@5 | Rank 1 | p50 ms | p95 ms | Added p95 vs vector | Zero-result queries |
|---|---|---|---|---|---|---|---|
| Vector only (baseline) | 44/50 (88%) | 0.751 | 32/50 | 31.6 | 38.8 | baseline | 0 |
| BM25 only | 38/50 (76%) | 0.694 | 32/50 | 0.4 | 0.7 | -38.1 | 0 |
| Hybrid, plain RRF | 44/50 (88%) | 0.744 | 32/50 | 32.9 | 40.2 | +1.4 | 0 |
| Hybrid, tuned RRF | 44/50 (88%) | 0.781 | 35/50 | 33.4 | 40.2 | +1.4 | 0 |
| Vector + rerank top 50 | 43/50 (86%) | 0.804 | 38/50 | 2166.1 | 3949.3 | +3910.5 | 0 |
| Hybrid + rerank top 20 | 43/50 (86%) | 0.804 | 38/50 | 962.1 | 3472.1 | +3433.3 | 0 |
| Hybrid + rerank top 50 | 43/50 (86%) | 0.804 | 38/50 | 1232.6 | 1766.0 | +1727.3 | 0 |

Recall@5 by question type (hits / questions):

| Setup | Exact codes | Rare terms and names | Paraphrased questions | Code plus description |
|---|---|---|---|---|
| Vector only (baseline) | 13/14 | 9/10 | 14/16 | 8/10 |
| BM25 only | 14/14 | 10/10 | 7/16 | 7/10 |
| Hybrid, plain RRF | 14/14 | 10/10 | 12/16 | 8/10 |
| Hybrid, tuned RRF | 13/14 | 9/10 | 14/16 | 8/10 |
| Vector + rerank top 50 | 14/14 | 10/10 | 13/16 | 6/10 |
| Hybrid + rerank top 20 | 14/14 | 10/10 | 13/16 | 6/10 |
| Hybrid + rerank top 50 | 14/14 | 10/10 | 13/16 | 6/10 |

Question by question against vector only (rank of the right passage in the top 5;
a miss counts as worse than any rank):

| Setup | Better | Worse | Same |
|---|---|---|---|
| BM25 only | 11 | 13 | 26 |
| Hybrid, plain RRF | 10 | 7 | 33 |
| Hybrid, tuned RRF | 3 | 0 | 47 |
| Vector + rerank top 50 | 12 | 5 | 33 |
| Hybrid + rerank top 20 | 12 | 5 | 33 |
| Hybrid + rerank top 50 | 12 | 5 | 33 |

Reranking cost and what the reranker was given:

| Setup | Pairs scored per query | Rerank ms per query (mean) | Gold passage in the pool |
|---|---|---|---|
| Vector + rerank top 50 | 50 | 2269 | 49/50 in top 50 |
| Hybrid + rerank top 20 | 20 | 1062 | 48/50 in top 20 |
| Hybrid + rerank top 50 | 50 | 1229 | 49/50 in top 50 |
