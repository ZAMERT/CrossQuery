# v3 dev RRF weight sweep

528 dev queries. Each score averages the three forums equally. The two branches are BM25 on the English back-translation and dense on the Chinese query. RRF uses the existing top-1000 rankings with c=60. Alpha is the BM25 weight.

| Alpha | Full nDCG@10 | Mixed nDCG@10 | Natural nDCG@10 | Mean across variants |
|---:|---:|---:|---:|---:|
| 0.00 | 0.3904 | 0.4282 | 0.3890 | 0.4025 |
| 0.25 | 0.4047 | 0.4291 | 0.4020 | 0.4119 |
| 0.50 | 0.3859 | 0.4085 | 0.3698 | 0.3881 |
| 0.75 | 0.3645 | 0.3765 | 0.3361 | 0.3590 |
| 1.00 | 0.3002 | 0.3099 | 0.2735 | 0.2945 |

Best overall alpha: **0.25**. Best setting using both branches: **0.25**. Weights are selected by the mean nDCG@10 across the three query variants. Alpha 0 is direct dense and alpha 1 is translated BM25.

| Variant | System | nDCG@10 | MRR@10 | Recall@100 |
|---|---|---:|---:|---:|
| full | Direct dense | 0.3904 | 0.3758 | 0.7392 |
| full | Hybrid, alpha=0.25 | 0.4047 | 0.3941 | 0.7658 |
| full | Translated dense | 0.4373 | 0.4254 | 0.7954 |
| mixed | Direct dense | 0.4282 | 0.4171 | 0.7884 |
| mixed | Hybrid, alpha=0.25 | 0.4291 | 0.4192 | 0.8059 |
| mixed | Translated dense | 0.4480 | 0.4361 | 0.7974 |
| natural | Direct dense | 0.3890 | 0.3735 | 0.7507 |
| natural | Hybrid, alpha=0.25 | 0.4020 | 0.3919 | 0.7710 |
| natural | Translated dense | 0.4269 | 0.4162 | 0.7939 |

The saved hybrid results at alpha 0.5 and the standalone endpoints were reproduced exactly.
