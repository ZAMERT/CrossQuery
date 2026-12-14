# P0 offline optimization on natural v3 dev

528 dev queries, three forums weighted equally, binary qrels. Weights are searched from 0 to 1 in steps of 0.05. All runs use cached candidates and model scores.

## Min-Max score fusion and rerank RRF

Score fusion normalizes dense and reranker scores separately per query within the reranked prefix. Constant scores map to zero and ties keep the dense order. Positions beyond the prefix remain unchanged. Weight 0 reproduces reranker-only and weight 1 reproduces dense-only for every depth and constant.

| Depth | Best Min-Max nDCG@10 | Dense weight | Best RRF nDCG@10 | Dense weight | RRF c |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.4539 | 25% | 0.4561 | 30% | 1 |
| 20 | 0.4668 | 40% | 0.4659 | 30% | 1 |
| 50 | 0.4722 | 45% | 0.4708 | 40% | 1 |
| 100 | 0.4729 | 55% | 0.4697 | 45% | 10 |

| RRF c | Best depth | Dense weight | nDCG@10 | MRR@10 |
|---:|---:|---:|---:|---:|
| 1 | 50 | 40% | 0.4708 | 0.4602 |
| 10 | 100 | 45% | 0.4697 | 0.4608 |
| 30 | 50 | 45% | 0.4693 | 0.4592 |
| 60 | 50 | 40% | 0.4686 | 0.4589 |

The previous RRF setting (top 50, dense weight 40%, c=60) reproduces nDCG@10 **0.4686**.

## Dual-language dense candidates

Dual-language RRF uses c=60, with the listed weight on direct Chinese dense and the rest on translated dense. The merged list is capped at 1,000 documents. English uses the original English query and the same dense index.

| Run | nDCG@10 | MRR@10 | Recall@20 | Recall@50 | Recall@100 | Oracle d20 | Oracle d50 | Oracle d100 | Oracle d1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Translated dense | 0.4269 | 0.4162 | 0.6411 | 0.7335 | 0.7939 | 0.6560 | 0.7457 | 0.8061 | 0.9419 |
| Direct Chinese dense | 0.3890 | 0.3735 | 0.5716 | 0.6892 | 0.7507 | 0.5883 | 0.7039 | 0.7655 | 0.9182 |
| Best fused nDCG@10 (15% Chinese) | 0.4293 | 0.4161 | 0.6393 | 0.7384 | 0.7947 | 0.6543 | 0.7513 | 0.8067 | 0.9419 |
| English dense reference | 0.4564 | 0.4509 | 0.6417 | 0.7452 | 0.7963 | 0.6569 | 0.7583 | 0.8083 | 0.9358 |

| Candidate depth | Best Chinese weight by oracle | Best dual oracle nDCG@10 | Gain over translated dense |
|---:|---:|---:|---:|
| 20 | 5% | 0.6566 | +0.0006 |
| 50 | 35% | 0.7523 | +0.0066 |
| 100 | 20% | 0.8079 | +0.0018 |
| 1000 | 20% | 0.9429 | +0.0010 |

The next table counts queries with at least one labeled relevant document in each branch's prefix. Union recall uses the deduplicated union of both prefixes, before imposing any fixed-size RRF cutoff.

| Per-branch depth | Both hit | Chinese only | Translated only | Neither hit | Mean shared documents | Union recall |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 320 | 13 | 46 | 149 | 12.0 | 0.6651 |
| 50 | 374 | 17 | 34 | 103 | 30.8 | 0.7627 |
| 100 | 409 | 13 | 31 | 75 | 63.5 | 0.8197 |
| 1000 | 490 | 3 | 13 | 22 | 700.1 | 0.9420 |
