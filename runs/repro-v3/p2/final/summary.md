# CrossQuery P2 dev results

The default translation is `mt_plain_natural`. The Quality preset retains the P1 RR50 configuration with per-query, per-depth Min-Max normalization of the Dense, Chinese CE, and translated English CE scores. The three weights are 40%, 45%, and 15%. All effectiveness metrics use the 528 v3 natural dev queries and equal forum weights.

## Score scale and candidate fusion

At fixed P1 Quality settings, switching from sigmoid scores to logits changes nDCG@10 from **0.4771** to **0.4743**. Fast gains 0.0024 with logits and Balanced loses 0.0018. All six paired 95% intervals include zero. The English cache stores the original logits. The Chinese cache stores unsaturated sigmoid scores, so its logits were approximated with the inverse sigmoid. The same inversion applied to the English cache gives a maximum absolute error of 0.00017 against its saved logits. The presets use sigmoid. [Score comparison](offline.md) · [Per-query metrics](score_scale_per_query.csv)

Equal-weight RRF between the Plain and Technical-aware rankings achieves the best fused dense nDCG@10 of **0.4313**, compared with Plain at 0.4269 and Technical-aware at 0.4253. The best blend at Oracle depth 50 scores **0.7576**, below Technical-aware alone at **0.7586**. The corresponding depth-100 ceiling is 0.8153 for the best blend and 0.8161 for Technical-aware alone. Candidate fusion received no CE evaluation. [Fusion grid and oracle results](offline.md) · [Per-query metrics](candidate_fusion_per_query.csv)

## Translation strategy

| Strategy | Dense nDCG@10 | Recall@50 | Recall@100 | Oracle nDCG@10 at 50 | Oracle nDCG@10 at 100 | Fixed P1 nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 0.4269 | 0.7335 | 0.7939 | 0.7457 | 0.8061 | **0.4771** |
| Technical-aware | 0.4253 | 0.7466 | 0.8045 | 0.7586 | 0.8161 | 0.4713 |
| Retrieval-oriented | 0.4180 | 0.7122 | 0.7815 | 0.7245 | 0.7932 | — |

Technical-aware brought more relevant documents into the Top 50 and Top 100. The same P1 reranker and weights produced a lower final nDCG@10. Retrieval-oriented translation underperformed Plain in dense retrieval and stopped at that stage. The results, prompts, configuration, case review, and per-query scores are preserved in the original P2.2 directory. [P2.2 results](../summary.md) · [Plain baseline verification](../translation/baseline_verification.json) · [Translation variants](../translation/variants.jsonl) · [Reviewed cases](../reviewed_translation_cases.jsonl) · [Fixed P1 metrics by query](../fixed_p1_per_query.csv)

## Integrated ranking

| Preset | Depth | Dense / Chinese CE / English CE | CE pairs/query | Dev nDCG@10 |
|---|---:|---|---:|---:|
| Fast | 20 | 40% / 60% / 0% | 20 | 0.4668 |
| Balanced | 20 | 30% / 45% / 25% | 40 | 0.4718 |
| Quality | 50 | 40% / 45% / 15% | 100 | **0.4771** |

All three presets reproduce each cached P1 ranking on all 528 queries, including the untouched tail. The integrated weighted RRF implementation also reproduces the P1 Chinese CE RR50 setting with dense weight 40% and c=1 at **0.4708**. Quality equals the best P1 natural-query result and scores 0.0042 higher than P0’s Chinese-only Min-Max RR100 result of 0.4729 on dev. P1's paired interval for that difference spans zero. [Ranking verification](integration_verification.json) · [P0 results](../../results/p0_optimization_dev.md) · [P1 results](../../p1/results/summary.md)

## Efficiency

| Preset | Cached mean / P95 (s) | Estimated live serial mean / P95 (s) |
|---|---:|---:|
| Fast | 0.63 / 1.12 | 2.58 / 4.80 |
| Balanced | 1.25 / 2.15 | 3.19 / 5.50 |
| Quality | 2.94 / 4.68 | 4.88 / 7.55 |

The benchmark used 30 dev queries and three warmups on an RTX 5070 Laptop GPU, with CE batch size 4. Mean live Plain MT latency was 1.95 s and P95 was 3.99 s. The serial estimate adds the independently measured translation time for each query to the cached ranking time. Live translation matched the saved text for 28 of the 30 queries. [Per-stage mean, median, and P95](latency.md) · [Cached measurements](cached_latency.jsonl) · [Live measurements](live_translation_latency.jsonl)

Quality is the primary effectiveness configuration. Balanced is the lower-latency candidate. It reduces mean cached latency by 58% at a cost of 0.0053 dev nDCG@10. Fast serves the smallest CE budget at 20 pairs per query.

## Reproduction

From the project root with the `si650` environment active:

```bash
PYTHONPATH=src python scripts/p2_offline.py
PYTHONPATH=src python scripts/benchmark_p2.py verify
HF_HUB_OFFLINE=1 PYTHONPATH=src python -m si650_retrieval run --config configs/p2/quality.json
```

The integrated presets read the local CQADupStack corpus and BGE-M3 index. The two offline replay commands also read the original dev rankings under `runs/repro-v3/runs/dev/` and the translated-English CE cache under `runs/repro-v3/p1/cache/`. The candidate-fusion replay reads the P2.2 Technical-aware dense run under `runs/repro-v3/p2/runs/`. Keep those artifacts locally or regenerate them with the v3 configs, `scripts/cache_p1_reranker.py --task translated_en`, and `scripts/evaluate_p2_translation.py --retrieval-only`. The tables, per-query metrics, and P2.2 translation artifacts are versioned here.

For latency, run the `translation` phase against the local Ollama server with the pinned Gemma model, then release Gemma's GPU memory before running the `cached` phase. Use the same GPU and sample count in both phases. The `report` phase reads the measurements and writes the per-stage table. [Latency and efficiency results](latency.md)
