# v3 natural test results

2,119 test queries, equal forum weights.

| System | Dev nDCG@10 | Test nDCG@10 | Test MRR@10 | Test Recall@100 |
|---|---:|---:|---:|---:|
| Translate + BM25 | 0.2730 | 0.2427 | 0.2354 | 0.5562 |
| Direct Chinese Dense | 0.3890 | 0.3635 | 0.3498 | 0.7183 |
| Translated Dense | 0.4269 | 0.3990 | 0.3855 | 0.7609 |
| English Dense Reference | 0.4564 | 0.4195 | 0.4131 | 0.7753 |
| Chinese CE + Fusion | 0.4729 | 0.4331 | 0.4233 | 0.7609 |
| CrossQuery-Fast | 0.4668 | 0.4288 | 0.4209 | 0.7609 |
| CrossQuery-Balanced | 0.4718 | 0.4272 | 0.4191 | 0.7609 |
| CrossQuery-Quality | 0.4771 | 0.4325 | 0.4224 | 0.7609 |
| English Dense + CE + Fusion | 0.4846 | 0.4426 | 0.4358 | 0.7753 |

Translated Dense, Fast, and Balanced use Quality's saved test candidates and scores.
The Chinese RR100 baseline uses 55% dense and 45% Chinese CE. The English RR100 baseline uses 50% dense and 50% original-English CE. Both use the frozen dev Min-Max fusion settings.
