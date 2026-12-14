# v3 · bge-m3-2048 experiment results

Result links are relative to this report. Use `experiment plan` to see planned output directories.

| Split | Variant | System | Status | nDCG@10 | MRR@10 | Recall@100 | Result files |
|---|---|---|---|---:|---:|---:|---|
| dev | natural | translate-bm25 | pending | — | — | — | — |
| dev | natural | dense-direct | pending | — | — | — | — |
| dev | natural | dense-translated | pending | — | — | — | — |
| dev | natural | hybrid-rrf | pending | — | — | — | — |
| dev | natural | hybrid-rrf-tuned | pending | — | — | — | — |
| dev | natural | rerank-chinese | pending | — | — | — | — |
| dev | natural | crossquery-fast | pending | — | — | — | — |
| dev | natural | crossquery-balanced | pending | — | — | — | — |
| dev | natural | crossquery-quality | pending | — | — | — | — |
| dev | full | translate-bm25 | pending | — | — | — | — |
| dev | full | dense-direct | pending | — | — | — | — |
| dev | full | dense-translated | pending | — | — | — | — |
| dev | full | hybrid-rrf | pending | — | — | — | — |
| dev | full | hybrid-rrf-tuned | pending | — | — | — | — |
| dev | full | rerank-chinese | pending | — | — | — | — |
| dev | full | crossquery-fast | pending | — | — | — | — |
| dev | full | crossquery-balanced | pending | — | — | — | — |
| dev | full | crossquery-quality | pending | — | — | — | — |
| dev | mixed | translate-bm25 | pending | — | — | — | — |
| dev | mixed | dense-direct | pending | — | — | — | — |
| dev | mixed | dense-translated | pending | — | — | — | — |
| dev | mixed | hybrid-rrf | pending | — | — | — | — |
| dev | mixed | hybrid-rrf-tuned | pending | — | — | — | — |
| dev | mixed | rerank-chinese | pending | — | — | — | — |
| dev | mixed | crossquery-fast | pending | — | — | — | — |
| dev | mixed | crossquery-balanced | pending | — | — | — | — |
| dev | mixed | crossquery-quality | pending | — | — | — | — |
| dev | english | bm25-english | pending | — | — | — | — |
| dev | english | dense-english | pending | — | — | — | — |
| dev | english | rerank-english | pending | — | — | — | — |
| test | natural | translate-bm25 | pending | — | — | — | — |
| test | natural | dense-direct | pending | — | — | — | — |
| test | natural | dense-translated | pending | — | — | — | — |
| test | natural | hybrid-rrf | pending | — | — | — | — |
| test | natural | hybrid-rrf-tuned | pending | — | — | — | — |
| test | natural | rerank-chinese | pending | — | — | — | — |
| test | natural | crossquery-fast | pending | — | — | — | — |
| test | natural | crossquery-balanced | pending | — | — | — | — |
| test | natural | crossquery-quality | pending | — | — | — | — |
| test | full | translate-bm25 | complete | 0.2613 | 0.2552 | 0.5586 | [runs/experiments/v3/bge-m3-2048/test/full/translate-bm25/metrics.json](test/full/translate-bm25/metrics.json) · [per_query.jsonl](test/full/translate-bm25/per_query.jsonl) · [manifest.json](test/full/translate-bm25/manifest.json) |
| test | full | dense-direct | complete | 0.3555 | 0.3427 | 0.7176 | [runs/experiments/v3/bge-m3-2048/test/full/dense-direct/metrics.json](test/full/dense-direct/metrics.json) · [per_query.jsonl](test/full/dense-direct/per_query.jsonl) · [manifest.json](test/full/dense-direct/manifest.json) |
| test | full | dense-translated | complete | 0.4042 | 0.3938 | 0.7634 | [runs/experiments/v3/bge-m3-2048/test/full/dense-translated/metrics.json](test/full/dense-translated/metrics.json) · [per_query.jsonl](test/full/dense-translated/per_query.jsonl) · [manifest.json](test/full/dense-translated/manifest.json) |
| test | full | hybrid-rrf | complete | 0.3540 | 0.3471 | 0.7280 | [runs/experiments/v3/bge-m3-2048/test/full/hybrid-rrf/metrics.json](test/full/hybrid-rrf/metrics.json) · [per_query.jsonl](test/full/hybrid-rrf/per_query.jsonl) · [manifest.json](test/full/hybrid-rrf/manifest.json) |
| test | full | hybrid-rrf-tuned | complete | 0.3772 | 0.3652 | 0.7317 | [runs/experiments/v3/bge-m3-2048/test/full/hybrid-rrf-tuned/metrics.json](test/full/hybrid-rrf-tuned/metrics.json) · [per_query.jsonl](test/full/hybrid-rrf-tuned/per_query.jsonl) · [manifest.json](test/full/hybrid-rrf-tuned/manifest.json) |
| test | full | rerank-chinese | complete | 0.4415 | 0.4300 | 0.7634 | [runs/experiments/v3/bge-m3-2048/test/full/rerank-chinese/metrics.json](test/full/rerank-chinese/metrics.json) · [per_query.jsonl](test/full/rerank-chinese/per_query.jsonl) · [manifest.json](test/full/rerank-chinese/manifest.json) |
| test | full | crossquery-fast | complete | 0.4335 | 0.4245 | 0.7634 | [runs/experiments/v3/bge-m3-2048/test/full/crossquery-fast/metrics.json](test/full/crossquery-fast/metrics.json) · [per_query.jsonl](test/full/crossquery-fast/per_query.jsonl) · [manifest.json](test/full/crossquery-fast/manifest.json) |
| test | full | crossquery-balanced | complete | 0.4332 | 0.4246 | 0.7634 | [runs/experiments/v3/bge-m3-2048/test/full/crossquery-balanced/metrics.json](test/full/crossquery-balanced/metrics.json) · [per_query.jsonl](test/full/crossquery-balanced/per_query.jsonl) · [manifest.json](test/full/crossquery-balanced/manifest.json) |
| test | full | crossquery-quality | complete | 0.4394 | 0.4283 | 0.7634 | [runs/experiments/v3/bge-m3-2048/test/full/crossquery-quality/metrics.json](test/full/crossquery-quality/metrics.json) · [per_query.jsonl](test/full/crossquery-quality/per_query.jsonl) · [manifest.json](test/full/crossquery-quality/manifest.json) |
| test | mixed | translate-bm25 | complete | 0.2723 | 0.2678 | 0.5763 | [runs/experiments/v3/bge-m3-2048/test/mixed/translate-bm25/metrics.json](test/mixed/translate-bm25/metrics.json) · [per_query.jsonl](test/mixed/translate-bm25/per_query.jsonl) · [manifest.json](test/mixed/translate-bm25/manifest.json) |
| test | mixed | dense-direct | complete | 0.3874 | 0.3781 | 0.7470 | [runs/experiments/v3/bge-m3-2048/test/mixed/dense-direct/metrics.json](test/mixed/dense-direct/metrics.json) · [per_query.jsonl](test/mixed/dense-direct/per_query.jsonl) · [manifest.json](test/mixed/dense-direct/manifest.json) |
| test | mixed | dense-translated | complete | 0.4065 | 0.3987 | 0.7647 | [runs/experiments/v3/bge-m3-2048/test/mixed/dense-translated/metrics.json](test/mixed/dense-translated/metrics.json) · [per_query.jsonl](test/mixed/dense-translated/per_query.jsonl) · [manifest.json](test/mixed/dense-translated/manifest.json) |
| test | mixed | hybrid-rrf | complete | 0.3691 | 0.3664 | 0.7463 | [runs/experiments/v3/bge-m3-2048/test/mixed/hybrid-rrf/metrics.json](test/mixed/hybrid-rrf/metrics.json) · [per_query.jsonl](test/mixed/hybrid-rrf/per_query.jsonl) · [manifest.json](test/mixed/hybrid-rrf/manifest.json) |
| test | mixed | hybrid-rrf-tuned | complete | 0.3965 | 0.3869 | 0.7585 | [runs/experiments/v3/bge-m3-2048/test/mixed/hybrid-rrf-tuned/metrics.json](test/mixed/hybrid-rrf-tuned/metrics.json) · [per_query.jsonl](test/mixed/hybrid-rrf-tuned/per_query.jsonl) · [manifest.json](test/mixed/hybrid-rrf-tuned/manifest.json) |
| test | mixed | rerank-chinese | complete | 0.4449 | 0.4376 | 0.7647 | [runs/experiments/v3/bge-m3-2048/test/mixed/rerank-chinese/metrics.json](test/mixed/rerank-chinese/metrics.json) · [per_query.jsonl](test/mixed/rerank-chinese/per_query.jsonl) · [manifest.json](test/mixed/rerank-chinese/manifest.json) |
| test | mixed | crossquery-fast | complete | 0.4383 | 0.4337 | 0.7647 | [runs/experiments/v3/bge-m3-2048/test/mixed/crossquery-fast/metrics.json](test/mixed/crossquery-fast/metrics.json) · [per_query.jsonl](test/mixed/crossquery-fast/per_query.jsonl) · [manifest.json](test/mixed/crossquery-fast/manifest.json) |
| test | mixed | crossquery-balanced | complete | 0.4378 | 0.4328 | 0.7647 | [runs/experiments/v3/bge-m3-2048/test/mixed/crossquery-balanced/metrics.json](test/mixed/crossquery-balanced/metrics.json) · [per_query.jsonl](test/mixed/crossquery-balanced/per_query.jsonl) · [manifest.json](test/mixed/crossquery-balanced/manifest.json) |
| test | mixed | crossquery-quality | complete | 0.4433 | 0.4359 | 0.7647 | [runs/experiments/v3/bge-m3-2048/test/mixed/crossquery-quality/metrics.json](test/mixed/crossquery-quality/metrics.json) · [per_query.jsonl](test/mixed/crossquery-quality/per_query.jsonl) · [manifest.json](test/mixed/crossquery-quality/manifest.json) |
| test | english | bm25-english | complete | 0.3068 | 0.3071 | 0.5872 | [runs/experiments/v3/bge-m3-2048/test/english/bm25-english/metrics.json](test/english/bm25-english/metrics.json) · [per_query.jsonl](test/english/bm25-english/per_query.jsonl) · [manifest.json](test/english/bm25-english/manifest.json) |
| test | english | dense-english | complete | 0.4195 | 0.4131 | 0.7753 | [runs/experiments/v3/bge-m3-2048/test/english/dense-english/metrics.json](test/english/dense-english/metrics.json) · [per_query.jsonl](test/english/dense-english/per_query.jsonl) · [manifest.json](test/english/dense-english/manifest.json) |
| test | english | rerank-english | complete | 0.4426 | 0.4358 | 0.7753 | [runs/experiments/v3/bge-m3-2048/test/english/rerank-english/metrics.json](test/english/rerank-english/metrics.json) · [per_query.jsonl](test/english/rerank-english/per_query.jsonl) · [manifest.json](test/english/rerank-english/manifest.json) |

## Archived analyses

- [Earlier dev runs](../../../dev)
