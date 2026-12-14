# P1 reranking optimization, v3 natural dev

528 dev queries, 2186 settings. Binary qrels and equal forum weights. All reranker variants use cached candidates. Score fusion uses per-query, per-depth Min-Max of the saved CrossEncoder sigmoid scores. The new caches also preserve raw logits.

| System | Selection | Method | Depth | Dense / Chinese CE / English CE weights | RRF c | nDCG@10 | MRR@10 | Recall@100 | CE pairs/query |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| chinese_ce | fixed P0 configuration | minmax | 100 | 55%/45%/0% | — | 0.4729 | 0.4624 | 0.7939 | 100 |
| chinese_ce | independently tuned | minmax | 100 | 55%/45%/0% | — | 0.4729 | 0.4624 | 0.7939 | 100 |
| chinese_ce | independently tuned | rrf | 50 | 40%/60%/0% | 1 | 0.4708 | 0.4602 | 0.7939 | 50 |
| translated_en | fixed P0 configuration | minmax | 100 | 55%/0%/45% | — | 0.4579 | 0.4498 | 0.7939 | 100 |
| translated_en | independently tuned | minmax | 20 | 30%/0%/70% | — | 0.4593 | 0.4484 | 0.7939 | 20 |
| translated_en | independently tuned | rrf | 50 | 45%/0%/55% | 10 | 0.4580 | 0.4463 | 0.7939 | 50 |
| english_reference | fixed P0 configuration | minmax | 100 | 55%/0%/45% | — | 0.4825 | 0.4758 | 0.7963 | 100 |
| english_reference | independently tuned | minmax | 100 | 50%/0%/50% | — | 0.4846 | 0.4791 | 0.7963 | 100 |
| english_reference | independently tuned | rrf | 50 | 45%/0%/55% | 1 | 0.4841 | 0.4780 | 0.7963 | 50 |
| bilingual | best two-language CE | minmax | 20 | 0%/65%/35% | — | 0.4619 | 0.4523 | 0.7939 | 40 |
| bilingual | best three-way fusion | minmax | 50 | 40%/45%/15% | — | 0.4771 | 0.4678 | 0.7939 | 100 |

## Best natural-query configuration by CE budget

| Max CE pairs/query | System | Method | Depth | Dense / Chinese CE / English CE weights | nDCG@10 |
|---:|---|---|---:|---|---:|
| 10 | chinese_ce | rrf | 10 | 30%/70%/0% | 0.4561 |
| 20 | chinese_ce | minmax | 20 | 40%/60%/0% | 0.4668 |
| 40 | bilingual | minmax | 20 | 30%/45%/25% | 0.4718 |
| 50 | chinese_ce | minmax | 50 | 45%/55%/0% | 0.4722 |
| 100 | bilingual | minmax | 50 | 40%/45%/15% | 0.4771 |
| 200 | bilingual | minmax | 50 | 40%/45%/15% | 0.4771 |

## Best nDCG@10 by depth and fusion method

| Depth | chinese_ce minmax | translated_en minmax | english_reference minmax | chinese_ce rrf | translated_en rrf | english_reference rrf |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.4539 | 0.4477 | 0.4734 | 0.4561 | 0.4482 | 0.4745 |
| 20 | 0.4668 | 0.4593 | 0.4769 | 0.4659 | 0.4576 | 0.4793 |
| 50 | 0.4722 | 0.4564 | 0.4839 | 0.4708 | 0.4580 | 0.4841 |
| 100 | 0.4729 | 0.4579 | 0.4846 | 0.4697 | 0.4549 | 0.4819 |

## Fusion versus pure reranking at the same depth

Fixed P0 settings use RR100 and 55% dense weight. Best Min-Max settings are selected separately for each reranker on dev.

| System | Setting | Depth | Improved | Degraded | Tied | Queries with a positive from below dense top 10 now in fusion top 10 | Queries with a positive lost from pure CE top 10 |
|---|---|---:|---:|---:|---:|---:|---:|
| chinese_ce | fixed_p0 | 100 | 120 | 73 | 335 | 41 | 25 |
| chinese_ce | best_minmax | 100 | 120 | 73 | 335 | 41 | 25 |
| translated_en | fixed_p0 | 100 | 140 | 67 | 321 | 32 | 26 |
| translated_en | best_minmax | 20 | 101 | 52 | 375 | 33 | 10 |

On the shared candidates, pure Chinese CE scores higher than pure translated-English CE on 134 queries, English scores higher on 87, and 307 tie. Only Chinese CE finds a positive in the top 10 for 37 queries, and only English CE does so for 22 queries.
The best three-way system preserves a top-10 hit on 30/37 Chinese-only hits and 16/22 English-only hits.

| Comparison against fixed P0 Chinese CE | ΔnDCG@10 | 95% paired bootstrap interval |
|---|---:|---:|
| Translated English CE, fixed P0 | -0.0151 | [-0.0286, -0.0021] |
| Best three-way fusion, tuned on dev | +0.0042 | [-0.0022, +0.0108] |

Intervals resample queries within each forum. The comparison involving a winner selected on dev is exploratory.

| New score cache | Pairs | Batched inference seconds |
|---|---:|---:|
| translated_en | 52800 | 1601.1 |
| english_reference | 52800 | 1618.9 |

Batched inference times measure this offline scoring run, not online query latency. A bilingual system makes two CE evaluations for each candidate it reranks.
