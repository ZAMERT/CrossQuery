| Run | Role | nDCG@10 | MRR@10 | R@100 | android | programmers | unix |
|---|---|---|---|---|---|---|---|
| random | Baseline (mean of 5 seeds) | 0.000 | 0.000 | 0.005 | 0.000 | 0.000 | 0.000 |
| bm25_en | Reference (EN) | 0.331 | 0.333 | 0.624 | 0.383 | 0.362 | 0.249 |
| dense_en | Reference (EN) | 0.456 | 0.451 | 0.796 | 0.511 | 0.447 | 0.412 |
| bm25_mt_full | Translate + BM25 | 0.300 | 0.298 | 0.569 | 0.340 | 0.307 | 0.253 |
| bm25_mt_mixed | Translate + BM25 | 0.310 | 0.306 | 0.594 | 0.363 | 0.317 | 0.250 |
| dense_zh_full | Direct CLIR | 0.390 | 0.376 | 0.739 | 0.454 | 0.372 | 0.345 |
| dense_zh_mixed | Direct CLIR | 0.428 | 0.417 | 0.788 | 0.478 | 0.435 | 0.371 |
| dense_mt_full | Translate + dense | 0.437 | 0.425 | 0.795 | 0.489 | 0.429 | 0.394 |
| dense_mt_mixed | Translate + dense | 0.448 | 0.436 | 0.797 | 0.496 | 0.443 | 0.405 |
| hybrid_full | Hybrid RRF | 0.386 | 0.384 | 0.753 | 0.454 | 0.378 | 0.326 |
| hybrid_mixed | Hybrid RRF | 0.409 | 0.406 | 0.790 | 0.477 | 0.416 | 0.333 |
| bm25_mt_natural | Translate + BM25 | 0.273 | 0.266 | 0.573 | 0.301 | 0.266 | 0.253 |
| dense_zh_natural | Direct CLIR | 0.389 | 0.374 | 0.751 | 0.475 | 0.339 | 0.353 |
| dense_mt_natural | Translate + dense | 0.427 | 0.416 | 0.794 | 0.483 | 0.414 | 0.383 |
| hybrid_natural | Hybrid RRF | 0.370 | 0.363 | 0.765 | 0.419 | 0.370 | 0.320 |

Per-forum columns are nDCG@10. Macro = mean over the three forums.

zh_mixed differs from zh_full for 410/528 dev queries.

| Comparison | Queries | mean ΔnDCG@10 (A−B) | p (paired randomization) |
|---|---|---|---|
| RQ1: direct vs translate (dense, ZH-full): dense_zh_full vs dense_mt_full | 528 | -0.048 | 0.0001 |
| RQ1: direct vs translate (dense, ZH-mixed): dense_zh_mixed vs dense_mt_mixed | 528 | -0.021 | 0.0064 |
| RQ2: ZH-full vs ZH-mixed (dense): dense_zh_full vs dense_zh_mixed | 410 | -0.049 | 0.0001 |
| RQ2: ZH-full vs ZH-mixed (translate + BM25): bm25_mt_full vs bm25_mt_mixed | 410 | -0.010 | 0.1303 |
| Hybrid vs direct dense (ZH-full): hybrid_full vs dense_zh_full | 528 | -0.006 | 0.6109 |
| Hybrid vs translate + BM25 (ZH-full): hybrid_full vs bm25_mt_full | 528 | +0.083 | 0.0001 |
| RQ1: direct vs translate (dense, ZH-natural): dense_zh_natural vs dense_mt_natural | 528 | -0.039 | 0.0002 |

Query-level, pooled over forums; p-values not yet Holm-corrected.
