Recall@5 and MRR@5 on the 50 test questions as the catalogue grows:

| Setup | 325 passages | 1,000 passages | 2,507 passages |
|---|---|---|---|
| Vector only (baseline) | 44/50 (0.751) | 44/50 (0.747) | 44/50 (0.740) |
| BM25 only | 38/50 (0.694) | 38/50 (0.680) | 38/50 (0.680) |
| Hybrid, plain RRF | 44/50 (0.744) | 44/50 (0.759) | 44/50 (0.759) |
| Hybrid, tuned RRF | 44/50 (0.781) | 44/50 (0.771) | 44/50 (0.761) |
| Hybrid + rerank top 20 | 43/50 (0.804) | 43/50 (0.804) | 43/50 (0.779) |

Codes, rare terms and names (hits / questions):

| Setup | 325 passages | 1,000 passages | 2,507 passages |
|---|---|---|---|
| Vector only (baseline) | 22/24 | 22/24 | 22/24 |
| BM25 only | 24/24 | 24/24 | 24/24 |
| Hybrid, plain RRF | 24/24 | 24/24 | 24/24 |
| Hybrid, tuned RRF | 22/24 | 22/24 | 22/24 |
| Hybrid + rerank top 20 | 24/24 | 24/24 | 23/24 |

Paraphrased and mixed (hits / questions):

| Setup | 325 passages | 1,000 passages | 2,507 passages |
|---|---|---|---|
| Vector only (baseline) | 22/26 | 22/26 | 22/26 |
| BM25 only | 14/26 | 14/26 | 14/26 |
| Hybrid, plain RRF | 20/26 | 20/26 | 20/26 |
| Hybrid, tuned RRF | 22/26 | 22/26 | 22/26 |
| Hybrid + rerank top 20 | 19/26 | 19/26 | 20/26 |
