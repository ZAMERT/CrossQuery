# P2.4 latency benchmark

30 paired dev queries, stratified by forum. 3 warm-up queries per configuration, then sequential requests on NVIDIA GeForce RTX 5070 Laptop GPU. The reranker batch size was 4. Model/index loading is excluded. Live translation was measured separately with the existing local Gemma prompt. The serial total adds same-query translation time to actual cached ranking time (without cache lookup); it is an estimate and excludes model switches and effects of different translations. 28/30 live translations exactly match the saved text.

| Configuration | Dev nDCG@10 | Stage | Mean ms | Median ms | P95 ms |
|---|---:|---|---:|---:|---:|
| fast | 0.4668 | cached_translation_lookup_ms | 0.0 | 0.0 | 0.0 |
| fast | 0.4668 | dense_ms | 31.8 | 30.8 | 41.0 |
| fast | 0.4668 | zh_ce_ms | 598.4 | 576.1 | 1075.6 |
| fast | 0.4668 | en_ce_ms | 0.0 | 0.0 | 0.0 |
| fast | 0.4668 | fusion_ms | 0.0 | 0.0 | 0.1 |
| fast | 0.4668 | cached_e2e_ms | 630.3 | 611.2 | 1116.1 |
| fast | 0.4668 | live_translation_ms | 1946.4 | 1675.5 | 3991.6 |
| fast | 0.4668 | estimated_serial_e2e_ms | 2576.6 | 2283.4 | 4801.3 |
| balanced | 0.4718 | cached_translation_lookup_ms | 0.0 | 0.0 | 0.0 |
| balanced | 0.4718 | dense_ms | 31.9 | 30.7 | 41.3 |
| balanced | 0.4718 | zh_ce_ms | 599.5 | 561.8 | 1051.0 |
| balanced | 0.4718 | en_ce_ms | 614.7 | 567.4 | 1061.4 |
| balanced | 0.4718 | fusion_ms | 0.0 | 0.0 | 0.1 |
| balanced | 0.4718 | cached_e2e_ms | 1246.2 | 1166.3 | 2152.9 |
| balanced | 0.4718 | live_translation_ms | 1946.4 | 1675.5 | 3991.6 |
| balanced | 0.4718 | estimated_serial_e2e_ms | 3192.6 | 2945.4 | 5495.2 |
| quality | 0.4771 | cached_translation_lookup_ms | 0.0 | 0.0 | 0.0 |
| quality | 0.4771 | dense_ms | 32.5 | 31.4 | 41.6 |
| quality | 0.4771 | zh_ce_ms | 1442.9 | 1261.3 | 2310.9 |
| quality | 0.4771 | en_ce_ms | 1462.1 | 1289.1 | 2328.0 |
| quality | 0.4771 | fusion_ms | 0.1 | 0.0 | 0.1 |
| quality | 0.4771 | cached_e2e_ms | 2937.6 | 2569.4 | 4678.9 |
| quality | 0.4771 | live_translation_ms | 1946.4 | 1675.5 | 3991.6 |
| quality | 0.4771 | estimated_serial_e2e_ms | 4884.0 | 4795.6 | 7554.8 |
