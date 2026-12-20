Recall@5 and MRR@5 on the 50 test questions as the catalogue grows:

| Setup | 325 base | 830 + fault codes | 3,012 + fault codes + products |
|---|---|---|---|
| Vector only (baseline) | 44/50 (0.751) | 44/50 (0.741) | 43/50 (0.730) |
| BM25 only | 38/50 (0.694) | 37/50 (0.687) | 37/50 (0.687) |
| Hybrid, plain RRF | 44/50 (0.744) | 42/50 (0.733) | 42/50 (0.753) |
| Hybrid, tuned RRF | 44/50 (0.781) | 44/50 (0.753) | 44/50 (0.766) |
| Hybrid + rerank top 20 | 43/50 (0.804) | 40/50 (0.780) | 41/50 (0.775) |

Codes, rare terms and names (hits / questions):

| Setup | 325 base | 830 + fault codes | 3,012 + fault codes + products |
|---|---|---|---|
| Vector only (baseline) | 22/24 | 22/24 | 21/24 |
| BM25 only | 24/24 | 24/24 | 24/24 |
| Hybrid, plain RRF | 24/24 | 22/24 | 22/24 |
| Hybrid, tuned RRF | 22/24 | 22/24 | 22/24 |
| Hybrid + rerank top 20 | 24/24 | 22/24 | 22/24 |

Paraphrased and mixed (hits / questions):

| Setup | 325 base | 830 + fault codes | 3,012 + fault codes + products |
|---|---|---|---|
| Vector only (baseline) | 22/26 | 22/26 | 22/26 |
| BM25 only | 14/26 | 13/26 | 13/26 |
| Hybrid, plain RRF | 20/26 | 20/26 | 20/26 |
| Hybrid, tuned RRF | 22/26 | 22/26 | 22/26 |
| Hybrid + rerank top 20 | 19/26 | 18/26 | 19/26 |
