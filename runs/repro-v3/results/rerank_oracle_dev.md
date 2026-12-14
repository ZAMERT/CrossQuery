# Natural v3 dev reranking ceilings

528 dev queries, three forums weighted equally. The oracle uses binary relevance labels to move known positives to the front of the candidate prefix. Documents outside that prefix keep their original order. The nDCG denominator uses all labeled positives for the query.

| Depth | Actual nDCG@10 | Oracle nDCG@10 | Actual nDCG@20 | Oracle nDCG@20 | Queries with a positive in the prefix |
|---:|---:|---:|---:|---:|---:|
| No reranking | 0.4269 | — | 0.4500 | — | — |
| 10 | 0.4516 | 0.5804 | 0.4747 | 0.6034 | 331/528 |
| 20 | 0.4563 | 0.6560 | 0.4729 | 0.6554 | 366/528 |
| 50 | 0.4543 | 0.7457 | 0.4747 | 0.7447 | 408/528 |
| 100 | 0.4447 | 0.8061 | 0.4707 | 0.8049 | 440/528 |
| 1000 | — | 0.9419 | — | 0.9404 | 503/528 |

| First stage, natural queries | Top 20 oracle nDCG@10 | Top 20 oracle nDCG@20 |
|---|---:|---:|
| Translated dense | 0.6560 | 0.6554 |
| Direct Chinese dense | 0.5883 | 0.5875 |
| Translated BM25 | 0.4419 | 0.4417 |
| Hybrid RRF (alpha 0.25) | 0.6151 | 0.6142 |
