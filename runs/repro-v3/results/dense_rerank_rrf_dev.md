# Dense + reranker RRF on v3 dev

Source run: `v3_dev_dense_mt_natural_rr20`. 528 dev queries, three forums weighted equally. The inputs are the original dense order and the order after reranking the first 20 candidates. Both rankings contain the same documents and agree beyond position 20. RRF uses c=60. Weight 0 keeps the reranker order and weight 1 keeps the dense order.

| Dense weight | Reranker weight | nDCG@10 | MRR@10 | Recall@100 |
|---:|---:|---:|---:|---:|
| 0.00 | 1.00 | 0.4563 | 0.4465 | 0.7939 |
| 0.25 | 0.75 | 0.4653 | 0.4565 | 0.7939 |
| 0.50 | 0.50 | 0.4603 | 0.4530 | 0.7939 |
| 0.75 | 0.25 | 0.4483 | 0.4383 | 0.7939 |
| 1.00 | 0.00 | 0.4269 | 0.4162 | 0.7939 |

Best dense weight by nDCG@10: **0.25**.
