"""Verify P2 configs on cached dev scores and benchmark a fixed dev sample."""

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from cache_p1_reranker import saved_run
from evaluate_p1 import CandidatePool, matrix_from_rows, normalize, open_cache, rank_minmax, rank_rrf
from p2_offline import SETTINGS
from translate_p2 import BASE_URL, MODEL, TEMPERATURE, local_model, verify_baseline
from translate_queries import BACK_PROMPT, chat
from si650_retrieval.data import read_qrels
from si650_retrieval.indexing import Index
from si650_retrieval.io import file_hash, read_jsonl, unique, write_json, write_jsonl
from si650_retrieval.reranking import CrossEncoderReranker, RerankPlan, resolve_dense_query


NAMES = ("fast", "balanced", "quality")
VARIANTS = Path("data/query_variants_v3_back.jsonl")
DATA = Path("data/cqadupstack")
RUNS = Path("runs/repro-v3/runs/dev")
CACHE = Path("runs/repro-v3/p1/cache")
CONFIGS = Path("configs/p2")
SEED = 650


def load_configs():
    return {name: json.loads((CONFIGS / f"{name}.json").read_text(encoding="utf-8")) for name in NAMES}


def read_dev():
    rows = [q for q in read_jsonl(DATA / "queries.jsonl") if q["split"] == "dev"]
    if len(rows) != 528:
        raise ValueError("Expected the original 528 dev queries")
    return rows


def sample_queries(per_forum):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for q in read_dev():
        groups[q["forum"]].append(q)
    sample, warmup = [], []
    for forum in sorted(groups):
        picks = rng.sample(sorted(groups[forum], key=lambda row: row["query_id"]), per_forum + 1)
        warmup.append(picks[0])
        sample.extend(picks[1:])
    rng.shuffle(sample)
    return sample, warmup


def verify(output):
    queries = read_dev()
    qids = [q["query_id"] for q in queries]
    ids = set(qids)
    relevant = defaultdict(set)
    for qid, did, grade in read_qrels(DATA / "qrels.tsv"):
        if qid in ids and grade > 0:
            relevant[qid].add(did)
    inputs = {name: file_hash(DATA / name) for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
    inputs["variants"] = file_hash(VARIANTS)
    source, rows = saved_run(RUNS, "dense_mt_natural", inputs, ids)
    ranks = {r["query_id"]: r["first_stage"] for r in rows}
    pool = CandidatePool({qid: hits[:100] for qid, hits in ranks.items()}, qids, relevant,
                         np.array([q["forum"] for q in queries]))
    del rows
    model = None
    chinese = {}
    for depth in (20, 50):
        meta, rows = saved_run(RUNS, f"dense_mt_natural_rr{depth}", inputs, ids)
        model = meta["config"]["reranker"]
        chinese[depth] = matrix_from_rows(rows, pool)
    english, _ = open_cache(CACHE, "translated_en", source, inputs, model, pool)
    records = {}

    def compare(name, plan, expected, **matrices):
        depth = plan.depth
        for i, qid in enumerate(qids):
            hits = ranks[qid]
            docs = [did for did, _ in hits[:depth]]
            signals = {signal: dict(zip(docs, matrix[i])) for signal, matrix in matrices.items()}
            actual = plan.fuse(hits, signals)
            if ([did for did, _ in actual[:depth]] != pool.docs[i, expected[i]].tolist()
                    or actual[depth:] != hits[depth:]):
                raise ValueError(f"Integrated ranking changed a cached result: {name}, {qid}")
        records[name] = {"matched_queries": len(qids), **pool.macro(pool.measure(expected))}

    for name, config in load_configs().items():
        plan = RerankPlan.from_config(config["reranker"], config["top_k"])
        depth, weights = SETTINGS[name]
        if resolve_dense_query(config) != "mt_plain_natural" or plan.depth != depth:
            raise ValueError(f"Unexpected integrated configuration: {name}")
        if any(plan.weights.get(k, 0) != w for k, w in zip(("dense", "zh", "en"), weights)):
            raise ValueError(f"Weights differ from P1: {name}")
        z, e = chinese[depth], english[:, :depth]
        offline = rank_minmax(normalize(pool.dense[:, :depth]), normalize(z), normalize(e), weights)
        compare(name, plan, offline, zh=z, en=e)

    # The strongest single-language RRF setting from P1 exercises the other fusion method.
    plan = RerankPlan.from_config({"query": "zh_natural", "depth": 50,
                                 "fusion": {"method": "rrf", "c": 1, "weights": {"dense": 0.4, "ce": 0.6}}}, 1000)
    z = chinese[plan.depth]
    ce_rank = np.argsort(np.argsort(-z, axis=1, kind="stable"), axis=1) + 1
    docs_in_id_order = np.argsort(pool.docs[:, :plan.depth], axis=1)
    offline = rank_rrf(np.arange(1, plan.depth + 1), ce_rank, docs_in_id_order, 0.4, plan.c)
    compare("p1_chinese_rrf", plan, offline, ce=z)
    write_json(output / "integration_verification.json", records)
    return records


def cached_benchmark(output, per_forum):
    configs = load_configs()
    plans = {name: RerankPlan.from_config(c["reranker"], c["top_k"]) for name, c in configs.items()}
    first = configs[NAMES[0]]
    shared_fields = ("data", "split", "method", "variants", "dense_index", "device", "top_k", "query_max_length")

    def reranker_settings(config):
        return {k: v for k, v in config["reranker"].items() if k not in {"queries", "depth", "fusion"}}

    if any(reranker_settings(c) != reranker_settings(first) or any(c[k] != first[k] for k in shared_fields)
           or resolve_dense_query(c) != resolve_dense_query(first) for c in configs.values()):
        raise ValueError("Benchmark configurations must share the same models and inference settings")
    data = (CONFIGS / first["data"]).resolve()
    variants_path = (CONFIGS / first["variants"]).resolve()
    if (first["split"] != "dev" or first["method"] != "dense" or data != DATA.resolve()
            or variants_path != VARIANTS.resolve()):
        raise ValueError("Use the original dense v3 natural dev benchmark inputs")
    sample, warmup = sample_queries(per_forum)
    variants = unique(read_jsonl(variants_path), "query_id")
    docs = unique(read_jsonl(data / "corpus.jsonl"), "doc_id")
    index_path = (CONFIGS / first["dense_index"]).resolve()
    index = Index(index_path, data / "corpus.jsonl", device=first["device"], query_max_length=first["query_max_length"])
    scorer = CrossEncoderReranker(first["reranker"], plans[NAMES[0]], first["device"])
    import torch

    rows = []
    for is_warmup, queries in ((True, warmup), (False, sample)):
        for i, q in enumerate(queries):
            for j in range(len(NAMES)):
                name = NAMES[(i + j) % len(NAMES)]
                scorer.plan = plans[name]
                if first["device"] == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                row = {**q, **variants[q["query_id"]]}
                translated = row[resolve_dense_query(first)]
                dense_start = time.perf_counter()
                hits = index.search(translated, row["forum"], first["top_k"])
                ce_start = time.perf_counter()
                _, _, timings = scorer.rank(row, hits, docs)
                end = time.perf_counter()
                if not is_warmup:
                    rows.append({"config": name, "query_id": q["query_id"], "forum": q["forum"],
                                 "cached_translation_lookup_ms": (dense_start - start) * 1000,
                                 "dense_ms": (ce_start - dense_start) * 1000, "zh_ce_ms": timings.get("ce_zh_ms", 0.0),
                                 "en_ce_ms": timings.get("ce_en_ms", 0.0), "fusion_ms": timings["rerank_fusion_ms"],
                                 "cached_e2e_ms": (end - start) * 1000})
            if not is_warmup and (i + 1) % 5 == 0:
                print(f"Cached ranking: {i + 1}/{len(queries)} dev queries across all three configurations", flush=True)
    write_jsonl(output / "cached_latency.jsonl", rows)
    write_json(output / "cached_benchmark_config.json", {"seed": SEED, "sample_per_forum": per_forum, "warmup_queries": len(warmup),
               "query_ids": [q["query_id"] for q in sample], "warmup_ids": [q["query_id"] for q in warmup],
               "torch_version": str(torch.__version__), "gpu": torch.cuda.get_device_name(0) if first["device"] == "cuda" else None,
               "configs": configs, "config_sha256": {name: file_hash(CONFIGS / f"{name}.json") for name in NAMES}})


def translation_benchmark(output, per_forum):
    import httpx
    from openai import OpenAI

    queries, plain = verify_baseline(Path("data/query_variants_v3_fwd.jsonl"), VARIANTS,
                                     Path("data/translation_cache_v3/back.jsonl"))
    model = local_model()
    sample, warmup = sample_queries(per_forum)
    rows = []
    with OpenAI(api_key="ollama", base_url=BASE_URL, http_client=httpx.Client(trust_env=False)) as client:
        for is_warmup, group in ((True, warmup), (False, sample)):
            for q in group:
                qid = q["query_id"]
                start = time.perf_counter()
                result = chat(client, MODEL, BACK_PROMPT.format(text=queries[qid]), TEMPERATURE)
                elapsed = (time.perf_counter() - start) * 1000
                if not result:
                    raise ValueError("Empty Plain MT benchmark response")
                if not is_warmup:
                    rows.append({"query_id": qid, "forum": q["forum"], "live_translation_ms": elapsed,
                                 "matches_cached_translation": result == plain[qid]})
    write_jsonl(output / "live_translation_latency.jsonl", rows)
    write_json(output / "translation_benchmark_config.json", {"model": MODEL, "base_url": BASE_URL,
               "temperature": TEMPERATURE, "prompt": BACK_PROMPT, "local_model": model, "warmup_queries": len(warmup),
               "concurrency": 1, "seed": SEED, "query_ids": [q["query_id"] for q in sample]})


def report(output):
    cached = read_jsonl(output / "cached_latency.jsonl")
    live = unique(read_jsonl(output / "live_translation_latency.jsonl"), "query_id")
    if any({r["query_id"] for r in cached if r["config"] == name} != set(live) for name in NAMES):
        raise ValueError("Cached and live phases used different queries")
    values = []
    for name in NAMES:
        rows = [r for r in cached if r["config"] == name]
        groups = {field: [r[field] for r in rows] for field in rows[0] if field.endswith("_ms")}
        groups["live_translation_ms"] = [live[r["query_id"]]["live_translation_ms"] for r in rows]
        groups["estimated_serial_e2e_ms"] = [r["cached_e2e_ms"] - r["cached_translation_lookup_ms"]
                                             + live[r["query_id"]]["live_translation_ms"] for r in rows]
        for stage, samples in groups.items():
            values.append({"config": name, "stage": stage, "mean_ms": float(np.mean(samples)),
                           "median_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95))})
    with (output / "latency_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    checks = json.loads((output / "integration_verification.json").read_text(encoding="utf-8"))
    run = json.loads((output / "cached_benchmark_config.json").read_text(encoding="utf-8"))
    batch_size = run["configs"][NAMES[0]]["reranker"]["batch_size"]
    matches = sum(r["matches_cached_translation"] for r in live.values())
    lines = ["# P2.4 latency benchmark", "", f"{len(live)} paired dev queries, stratified by forum. "
             f"{run['warmup_queries']} warm-up queries per configuration, then sequential requests on "
             f"{run['gpu']}. The reranker batch size was {batch_size}. "
             "Model/index loading is excluded. Live translation was measured separately with the existing local Gemma prompt. "
             "The serial total adds same-query translation time to actual cached ranking time (without cache lookup); "
             "it is an estimate and excludes model switches and effects of different translations. "
             f"{matches}/{len(live)} live translations exactly match the saved text.", "",
             "| Configuration | Dev nDCG@10 | Stage | Mean ms | Median ms | P95 ms |",
             "|---|---:|---|---:|---:|---:|"]
    for row in values:
        name, stage = row["config"], row["stage"]
        scores = " | ".join(f"{row[k]:.1f}" for k in ("mean_ms", "median_ms", "p95_ms"))
        lines.append(f"| {name} | {checks[name]['nDCG@10']:.4f} | {stage} | {scores} |")
    text = "\n".join(lines) + "\n"
    (output / "latency.md").write_text(text, encoding="utf-8")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("verify", "cached", "translation", "report"))
    parser.add_argument("--per-forum", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("runs/repro-v3/p2/final"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "verify":
        print(json.dumps(verify(args.output), indent=2))
    elif args.phase == "cached":
        cached_benchmark(args.output, args.per_forum)
    elif args.phase == "translation":
        translation_benchmark(args.output, args.per_forum)
    else:
        print(report(args.output), end="")


if __name__ == "__main__":
    main()
