"""Run the frozen v3 test table, reusing the completed Quality test scores."""

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from cache_p1_reranker import atomic_json, score_task
from si650_retrieval.data import read_qrels
from si650_retrieval.evaluation import evaluate
from si650_retrieval.io import file_hash, object_hash, read_jsonl, unique, write_json, write_jsonl
from si650_retrieval.pipeline import execute
from si650_retrieval.reranking import CrossEncoderReranker, RerankPlan, resolve_dense_query


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/repro-v3/p2/test"
CONFIGS = ROOT / "configs/p2"
DATA = ROOT / "data/cqadupstack"
VARIANTS = ROOT / "data/query_variants_v3_test_back.jsonl"
SETTINGS = (
    ("bm25_mt_natural", "Translate + BM25", 0.2730),
    ("dense_zh_natural", "Direct Chinese Dense", 0.3890),
    ("dense_mt_natural", "Translated Dense", 0.4269),
    ("dense_en", "English Dense Reference", 0.4564),
    ("chinese_ce", "Chinese CE + Fusion", 0.4729),
    ("fast", "CrossQuery-Fast", 0.4668),
    ("balanced", "CrossQuery-Balanced", 0.4718),
    ("quality", "CrossQuery-Quality", 0.4771),
    ("english_ce", "English Dense + CE + Fusion", 0.4846),
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_source(name, expected, ids):
    path = OUT / name
    manifest = load(path / "manifest.json")
    scores = path / "scores.jsonl"
    if manifest["config"]["split"] != "test" or manifest["input_hashes"] != expected:
        raise ValueError(f"Test inputs differ: {path}")
    if file_hash(scores) != manifest["outputs"]["scores.jsonl"]:
        raise ValueError(f"Test scores differ from the manifest: {path}")
    with scores.open(encoding="utf-8") as stream:
        rows = {row["query_id"]: (row["first_stage"][:100], row.get("rerank_signals", {}))
                for row in map(json.loads, stream)}
    if rows.keys() != ids or any(len(hits) != 100 for hits, _ in rows.values()):
        raise ValueError(f"Incomplete test candidates: {path}")
    return manifest, rows


def save_replay(name, queries, qrels, rankings, provenance):
    path = OUT / name
    manifest = path / "manifest.json"
    if manifest.is_file() and load(manifest) != provenance:
        raise ValueError(f"Existing replay uses different inputs: {path}")
    metrics, per_query = evaluate(list(queries.values()), qrels, rankings)
    write_jsonl(path / "per_query.jsonl", per_query)
    atomic_json(path / "metrics.json", metrics)
    atomic_json(manifest, provenance)
    print(f"{name}: {metrics['macro']['nDCG@10']:.4f}", flush=True)


def run_retriever(name, inputs):
    dev_path = ROOT / "runs/repro-v3/configs/dev" / f"{name}.json"
    config = load(dev_path)
    config.update(split="test", run_id=f"v3_test_{name}", output=str(OUT / name))
    for key in ("data", "dense_index", "lexical_index"):
        if key in config:
            config[key] = str((dev_path.parent / config[key]).resolve())
    if "variants" in config:
        config["variants"] = str(VARIANTS)
    folder = OUT / name
    if (folder / "manifest.json").is_file():
        existing = load(folder / "manifest.json")
        if existing["config"] != config or existing["input_hashes"] != inputs:
            raise ValueError(f"Existing run uses different inputs: {folder}")
        print(f"{name}: using completed run", flush=True)
        return
    print(f"{name}: running retrieval", flush=True)
    config_path = OUT / "configs" / f"{name}.json"
    write_json(config_path, config)
    metrics = execute(config_path, allow_test=True)
    print(f"{name}: {metrics['macro']['nDCG@10']:.4f}", flush=True)


def score_missing(name, source, rows, queries, qrels, inputs, reranker):
    chinese = name == "chinese_ce"
    label, batch_size = ("chinese_tail", 4) if chinese else ("english_ce", 16)
    field, reused = ("zh_natural", 50) if chinese else ("en_orig", 0)
    params = deepcopy(reranker)
    params.update(depth=100, queries={"ce": field}, batch_size=batch_size,
                  fusion={"method": "minmax", "weights": {"dense": 0.55 if chinese else 0.5,
                                                          "ce": 0.45 if chinese else 0.5}})
    plan = RerankPlan.from_config(params, 1000)
    candidates = {qid: hits[reused:] for qid, (hits, _) in rows.items()}
    args = SimpleNamespace(output=OUT / "score_cache", device="cuda", batch_size=batch_size, block_size=1024)
    cache = args.output / label
    if not (cache / "manifest.json").is_file():
        wanted = {did for hits in candidates.values() for did, _ in hits}
        with (DATA / "corpus.jsonl").open(encoding="utf-8") as stream:
            docs = {doc["doc_id"]: doc["contents"] for doc in map(json.loads, stream) if doc["doc_id"] in wanted}
        scorer = CrossEncoderReranker(params, plan, args.device)
        score_task(args, scorer.model, label, source, field, queries, docs, candidates, inputs, params)
    scores = cache / "scores.jsonl"
    metadata = load(cache / "manifest.json")
    saved = metadata["config"]
    expected = {"source_scores_sha256": source["outputs"]["scores.jsonl"], "input_hashes": inputs,
                "query_field": field, "model": params["model"], "revision": params["revision"],
                "activation": "Sigmoid", "max_length": params["max_length"], "batch_size": batch_size}
    if any(saved[k] != val for k, val in expected.items()) or metadata["scores_sha256"] != file_hash(scores):
        raise ValueError(f"Cached CE scores differ: {cache}")
    scored = unique(read_jsonl(scores), "query_id")
    if scored.keys() != rows.keys():
        raise ValueError(f"Wrong set of query IDs in {cache}")
    rankings = {}
    for qid, (hits, signals) in rows.items():
        extra = scored[qid]["rerank_scores"]
        if scored[qid]["first_stage"] != candidates[qid] or set(extra) != {did for did, _ in candidates[qid]}:
            raise ValueError(f"Unexpected CE candidates for {qid}")
        existing = signals["zh"] if chinese else {}
        rankings[qid] = plan.fuse(hits, {"ce": {**existing, **extra}})
    save_replay(name, queries, qrels, rankings, {"split": "test", "reranker": params, "input_hashes": inputs,
                "source_scores_sha256": source["outputs"]["scores.jsonl"], "reused_depth": reused,
                "additional_scores_sha256": metadata["scores_sha256"]})


def report():
    lines = ["# v3 natural test results", "", "2,119 test queries, equal forum weights.", "",
             "| System | Dev nDCG@10 | Test nDCG@10 | Test MRR@10 | Test Recall@100 |",
             "|---|---:|---:|---:|---:|"]
    for name, label, score in SETTINGS:
        path = OUT / name / "metrics.json"
        values = load(path)["macro"] if path.is_file() else {}
        metrics = [f"{values[k]:.4f}" if k in values else "—" for k in ("nDCG@10", "MRR@10", "Recall@100")]
        lines.append(f"| {label} | {score:.4f} | " + " | ".join(metrics) + " |")
    lines.extend(["", "Translated Dense, Fast, and Balanced use Quality's saved test candidates and scores.",
                  "The Chinese RR100 baseline uses 55% dense and 45% Chinese CE. "
                  "The English RR100 baseline uses 50% dense and 50% original-English CE. "
                  "Both use the frozen dev Min-Max fusion settings."])
    table = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(table, encoding="utf-8")
    print(table, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-test", action="store_true", required=True)
    parser.add_argument("--phase", choices=("cached", "retrieval", "rerank", "all"), default="all")
    args = parser.parse_args()
    os.environ.setdefault("JAVA_HOME", str(Path(sys.prefix) / "lib/jvm"))
    # Pyserini imports its optional OpenAI adapter before constructing the local Lucene searcher.
    os.environ.setdefault("OPENAI_API_KEY", "dummy")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")

    queries = unique([q for q in read_jsonl(DATA / "queries.jsonl") if q["split"] == "test"], "query_id")
    variants = unique(read_jsonl(VARIANTS), "query_id")
    if len(queries) != 2119 or queries.keys() != variants.keys():
        raise ValueError("Expected all 2,119 v3 test queries and corresponding variants")
    for qid, query in queries.items():
        query.update({field: variants[qid][field] for field in ("zh_natural", "mt_plain_natural")})
    qrels = [r for r in read_qrels(DATA / "qrels.tsv") if r[0] in queries]
    inputs = {name: file_hash(DATA / name) for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
    translated = {**inputs, "variants": file_hash(VARIANTS)}
    quality, rows = read_source("quality", translated, queries.keys())
    config = quality["config"]
    dev_quality = load(CONFIGS / "quality.json")
    frozen_keys = ("method", "top_k", "seed", "query_max_length", "device", "translation_strategy", "reranker")
    if (resolve_dense_query(config) != "mt_plain_natural" or
            any(config[key] != dev_quality[key] for key in frozen_keys)):
        raise ValueError("The saved Quality test run does not match the frozen Quality config")
    if any(any(set(scores.get(key, {})) != {did for did, _ in hits[:50]} for key in ("zh", "en"))
           for hits, scores in rows.values()):
        raise ValueError("Quality scores do not cover both CE branches for the first 50 candidates")

    if args.phase in ("cached", "all"):
        provenance = {"split": "test", "input_hashes": translated,
                      "source_scores_sha256": quality["outputs"]["scores.jsonl"]}
        save_replay("dense_mt_natural", queries, qrels, {qid: hits for qid, (hits, _) in rows.items()},
                    {**provenance, "dense_query": "mt_plain_natural"})
        for name in ("fast", "balanced"):
            preset = load(CONFIGS / f"{name}.json")
            plan = RerankPlan.from_config(preset["reranker"], preset["top_k"])
            shared = ("model", "revision", "max_length", "score_mode", "batch_size")
            if (any(preset["reranker"][k] != config["reranker"][k] for k in shared)
                    or plan.depth > 50 or any(config["reranker"]["queries"].get(k) != v for k, v in plan.queries.items())):
                raise ValueError(f"{name} requires different CE scores")
            rankings = {qid: plan.fuse(hits, signals) for qid, (hits, signals) in rows.items()}
            save_replay(name, queries, qrels, rankings, {**provenance, "dev_config_sha256": object_hash(preset),
                        "reranker": preset["reranker"]})
        report()
    if args.phase in ("retrieval", "all"):
        for name in ("bm25_mt_natural", "dense_zh_natural", "dense_en"):
            run_retriever(name, inputs if name == "dense_en" else translated)
            report()
    if args.phase in ("rerank", "all"):
        english, english_rows = read_source("dense_en", inputs, queries.keys())
        if (english["indexes"] != quality["indexes"] or resolve_dense_query(english["config"]) != "en_orig"):
            raise ValueError("English reference uses different retrieval inputs")
        score_missing("chinese_ce", quality, rows, queries, qrels, translated, config["reranker"])
        report()
        score_missing("english_ce", english, english_rows, queries, qrels, inputs, config["reranker"])
        report()


if __name__ == "__main__":
    main()
