# Dense + reranker RRF grid on v3 dev

528 natural dev queries, three forums weighted equally. RRF combines the original dense rank and the post-reranking rank with c=60. A dense weight of 0 means reranker only, and 1 means dense only. All settings use saved rankings without additional model inference.

## Coarse grid (nDCG@10 at 20 settings)

| Depth | 0% | 25% | 50% | 75% | 100% |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.4516 | 0.4537 | 0.4524 | 0.4348 | 0.4269 |
| 20 | 0.4563 | 0.4653 | 0.4603 | 0.4483 | 0.4269 |
| 50 | 0.4543 | 0.4677 | 0.4654 | 0.4530 | 0.4269 |
| 100 | 0.4447 | 0.4628 | 0.4659 | 0.4562 | 0.4269 |

## Fine grid (nDCG@10 at 64 settings)

| Dense weight | Top 10 | Top 20 | Top 50 | Top 100 |
|---:|---:|---:|---:|---:|
| 0% | 0.4516 | 0.4563 | 0.4543 | 0.4447 |
| 5% | 0.4516 | 0.4563 | 0.4551 | 0.4478 |
| 10% | 0.4516 | 0.4591 | 0.4574 | 0.4534 |
| 15% | 0.4529 | 0.4601 | 0.4632 | 0.4602 |
| 20% | 0.4536 | 0.4622 | 0.4650 | 0.4617 |
| 25% | 0.4537 | 0.4653 | 0.4677 | 0.4628 |
| 30% | 0.4542 | 0.4639 | 0.4641 | 0.4657 |
| 35% | 0.4529 | 0.4649 | 0.4663 | 0.4665 |
| 40% | 0.4544 | 0.4651 | 0.4686 | 0.4663 |
| 45% | 0.4533 | 0.4616 | 0.4679 | 0.4665 |
| 50% | 0.4524 | 0.4603 | 0.4654 | 0.4659 |
| 60% | 0.4434 | 0.4530 | 0.4583 | 0.4605 |
| 70% | 0.4411 | 0.4516 | 0.4557 | 0.4574 |
| 80% | 0.4312 | 0.4395 | 0.4504 | 0.4512 |
| 90% | 0.4269 | 0.4286 | 0.4375 | 0.4427 |
| 100% | 0.4269 | 0.4269 | 0.4269 | 0.4269 |

## Best setting at each depth across both grids

| Depth | Dense weight | nDCG@10 | MRR@10 | Recall@100 | Mean latency before fusion (ms) |
|---:|---:|---:|---:|---:|---:|
| 10 | 40% | 0.4544 | 0.4537 | 0.7939 | 355.8 |
| 20 | 25% | 0.4653 | 0.4565 | 0.7939 | 631.8 |
| 50 | 40% | 0.4686 | 0.4589 | 0.7939 | 1441.3 |
| 100 | 45% | 0.4665 | 0.4571 | 0.7939 | 2841.2 |

Best nDCG@10: **top 50, 40% dense weight**. In the case of a tie, the smaller depth and dense weight come first.
