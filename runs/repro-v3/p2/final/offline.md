# P2 offline checks

Score-scale comparison on the six existing dev settings. Chinese logits are reconstructed from unsaturated FP32 sigmoid values; English logits come from the model cache. No CE inference was used.

| Config | Depth | Sigmoid nDCG@10 | Logit nDCG@10 | Δ | 95% paired interval |
|---|---:|---:|---:|---:|---|
| fast | 20 | 0.4668 | 0.4693 | +0.0024 | [-0.0069, +0.0114] |
| balanced | 20 | 0.4718 | 0.4700 | -0.0018 | [-0.0108, +0.0069] |
| quality | 50 | 0.4771 | 0.4743 | -0.0028 | [-0.0122, +0.0065] |
| zh_p0 | 100 | 0.4729 | 0.4694 | -0.0035 | [-0.0140, +0.0067] |
| en_p1 | 20 | 0.4593 | 0.4542 | -0.0051 | [-0.0138, +0.0031] |
| en_fixed_p0 | 100 | 0.4579 | 0.4593 | +0.0014 | [-0.0083, +0.0110] |

Plain + Technical-aware candidate fusion, c=60, top 1,000 deduplicated candidates.

| Technical weight | nDCG@10 | Recall@50 | Oracle d20 | Oracle d50 | Oracle d100 | Oracle d1000 |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 0.4269 | 0.7335 | 0.6560 | 0.7457 | 0.8061 | 0.9419 |
| 25% | 0.4294 | 0.7359 | 0.6580 | 0.7483 | 0.8080 | 0.9423 |
| 50% | 0.4313 | 0.7423 | 0.6565 | 0.7542 | 0.8115 | 0.9402 |
| 75% | 0.4310 | 0.7459 | 0.6498 | 0.7576 | 0.8153 | 0.9342 |
| 100% | 0.4253 | 0.7466 | 0.6467 | 0.7586 | 0.8161 | 0.9342 |
