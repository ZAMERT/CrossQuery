# P2.2 prompt-only translation experiment

528 natural v3 dev queries. All systems use the same dense index and equal forum weights.

| Strategy | nDCG@10 | MRR@10 | Recall@20 | Recall@50 | Recall@100 | Oracle nDCG@10 d20 | Oracle nDCG@10 d50 | Oracle nDCG@10 d100 | Oracle nDCG@10 d1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mt_plain_natural | 0.4269 | 0.4162 | 0.6411 | 0.7335 | 0.7939 | 0.6560 | 0.7457 | 0.8061 | 0.9419 |
| mt_technical_natural | 0.4253 | 0.4137 | 0.6318 | 0.7466 | 0.8045 | 0.6467 | 0.7586 | 0.8161 | 0.9342 |
| mt_retrieval_natural | 0.4180 | 0.4024 | 0.6177 | 0.7122 | 0.7815 | 0.6307 | 0.7245 | 0.7932 | 0.9307 |

Best new strategy by dense nDCG@10: **mt_technical_natural**.

## Fixed P1 rerank and fusion

Top 50, Dense / Chinese CE / translated English CE = 40% / 45% / 15%.

| Strategy | nDCG@10 | MRR@10 | Recall@100 |
|---|---:|---:|---:|
| mt_plain_natural | 0.4771 | 0.4678 | 0.7939 |
| mt_technical_natural | 0.4713 | 0.4621 | 0.8045 |

Reused **29,536** prior CE scores. New scores: 1,264 Chinese, 22,000 translated English. No P1 tuning grid was repeated.
