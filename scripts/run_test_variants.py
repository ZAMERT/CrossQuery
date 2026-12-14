"""Evaluate the frozen full and mixed test suite on the shared v3 inputs."""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from cache_p1_reranker import atomic_json, score_task
from si650_retrieval.data import read_qrels
from si650_retrieval.evaluation import evaluate
from si650_retrieval.io import file_hash, read_jsonl, unique, write_jsonl
from si650_retrieval.pipeline import execute
from si650_retrieval.reranking import CrossEncoderReranker, RerankPlan
from si650_retrieval.retrieval import rrf


VARIANTS = ("full", "mixed")
METHODS = ("bm25_mt", "dense_zh", "dense_mt")
METRICS = ("nDCG@10", "MRR@10", "Recall@100")
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/test/full_mixed.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stream(path):
    with path.open(encoding="utf-8") as reader:
        yield from map(json.loads, reader)


def inputs_for(config):
    data, variants = Path(config["data"]), Path(config["variants"])
    inputs = {name: file_hash(data / name) for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
    inputs["variants"] = file_hash(variants)
    queries = unique([q for q in read_jsonl(data / "queries.jsonl") if q["split"] == "test"], "query_id")
    translations = unique(read_jsonl(variants), "query_id")
    if queries.keys() != translations.keys() or len(queries) != config["query_count"]:
        raise ValueError("Expected one translation row for each frozen test query")
    for qid, query in queries.items():
        for variant in VARIANTS:
            for field in (f"zh_{variant}", f"mt_plain_{variant}"):
                value = translations[qid].get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Missing {field} for {qid}")
                query[field] = value
    for key, backend in (("dense_index", "dense"), ("lexical_index", "pyserini")):
        path = Path(config[key])
        manifest = load(path / "manifest.json")
        if manifest["backend"] != backend or manifest["corpus_sha256"] != inputs["corpus.jsonl"]:
            raise ValueError(f"Index and corpus do not match: {path}")
        for name, expected in manifest["artifacts"].items():
            if file_hash(path / name) != expected:
                raise ValueError(f"Index file differs: {path / name}")
    qrels = [row for row in read_qrels(data / "qrels.tsv") if row[0] in queries]
    return inputs, queries, qrels


def retrieval_config(config, variant, method, output):
    run = {key: config[key] for key in ("data", "variants", "split", "top_k", "seed")}
    run.update(run_id=f"v3_test_{method}_{variant}", output=str(output / method))
    if method == "bm25_mt":
        run.update(method="bm25", lexical_index=config["lexical_index"], lexical_query=f"mt_plain_{variant}")
    else:
        field = f"zh_{variant}" if method == "dense_zh" else f"mt_plain_{variant}"
        run.update(method="dense", dense_index=config["dense_index"], dense_query=field,
                   query_max_length=config["query_max_length"], device=config["device"])
    return run


def saved_retrieval(output, run, inputs):
    scores = output / "scores.jsonl"
    manifest = load(output / "manifest.json")
    if (manifest["input_hashes"] != inputs or manifest["config"] != run
            or file_hash(scores) != manifest["outputs"]["scores.jsonl"]):
        raise ValueError(f"Saved retrieval does not match this experiment: {output}")
    return manifest, scores


def save_replay(output, queries, qrels, ranks, provenance):
    if ranks.keys() != queries.keys():
        raise ValueError(f"Ranking does not contain all test queries: {output}")
    manifest = output / "manifest.json"
    if manifest.is_file() and load(manifest) != provenance:
        raise ValueError(f"Output was generated under different settings: {output}")
    metrics, per_query = evaluate(list(queries.values()), qrels, ranks)
    write_jsonl(output / "per_query.jsonl", per_query)
    atomic_json(output / "metrics.json", metrics)
    atomic_json(manifest, provenance)
    print(f"{output.parent.name}/{output.name}: nDCG@10={metrics['macro']['nDCG@10']:.4f}", flush=True)


def retrieve(config, variant, output, inputs, queries, qrels):
    saved = {}
    for method in METHODS:
        run = retrieval_config(config, variant, method, output)
        target = output / method
        path = output / "configs" / f"{method}.json"
        if not (target / "manifest.json").is_file():
            atomic_json(path, run)
            print(f"{variant}/{method}: retrieving", flush=True)
            execute(path, allow_test=True)
        saved[method] = saved_retrieval(target, run, inputs)

    lexical, dense = (saved[name] for name in ("bm25_mt", "dense_zh"))
    weights = config["hybrid"]["bm25_weights"]
    constant = config["hybrid"]["rrf_c"]
    rankings = {name: {} for name in weights}
    for lrow, drow in zip(stream(lexical[1]), stream(dense[1]), strict=True):
        qid = lrow["query_id"]
        if qid != drow["query_id"] or qid in rankings["hybrid"]:
            raise ValueError("BM25 and direct dense runs do not cover the same ordered test queries")
        for name, weight in weights.items():
            rankings[name][qid] = rrf(lrow["first_stage"], drow["first_stage"], alpha=weight, c=constant, top_k=100)
    for name, weight in weights.items():
        save_replay(output / name, queries, qrels, rankings[name], {"split": "test", "input_hashes": inputs,
                    "method": "rrf", "bm25_weight": weight, "c": constant,
                    "scores_sha256": [run[0]["outputs"]["scores.jsonl"] for run in (lexical, dense)]})


def rerank(config, variant, output, inputs, queries, qrels):
    run = retrieval_config(config, variant, "dense_mt", output)
    source, path = saved_retrieval(output / "dense_mt", run, inputs)
    candidates = {row["query_id"]: row["first_stage"][:100] for row in stream(path)}
    if candidates.keys() != queries.keys() or any(len(hits) != 100 for hits in candidates.values()):
        raise ValueError("Expected 100 translated dense candidates per test query")
    settings = config["reranker"]
    fields = {"zh": f"zh_{variant}", "en": f"mt_plain_{variant}"}
    plans = {
        name: RerankPlan.from_config({**settings, "queries": fields, "depth": preset["depth"],
                                    "fusion": {"method": "minmax", "weights": preset["weights"]}}, config["top_k"])
        for name, preset in config["presets"].items()
    }
    cache = output / "score_cache"
    args = SimpleNamespace(output=cache, device=config["device"], batch_size=settings["batch_size"],
                           block_size=settings["block_size"])
    model, docs, signals = None, None, {}
    for branch, field in fields.items():
        depth = max(plan.depth for plan in plans.values() if branch in plan.queries)
        prefix = {qid: hits[:depth] for qid, hits in candidates.items()}
        folder = cache / branch
        if not (folder / "manifest.json").is_file():
            if model is None:
                wanted = {did for hits in candidates.values() for did, _ in hits}
                docs = {row["doc_id"]: row["contents"] for row in stream(Path(config["data"]) / "corpus.jsonl")
                        if row["doc_id"] in wanted}
                model = CrossEncoderReranker(settings, plans["quality"], config["device"]).model
                if type(model.activation_fn).__name__ != "Sigmoid":
                    raise ValueError("This suite requires the pinned sigmoid CrossEncoder")
            score_task(args, model, branch, source, field, queries, docs, prefix, inputs, settings, depth=depth)
        metadata = load(folder / "manifest.json")
        score_path = folder / "scores.jsonl"
        expected = {"query_field": field, "depth": depth, "input_hashes": inputs, "device": args.device,
                    "source_scores_sha256": source["outputs"]["scores.jsonl"], "activation": "Sigmoid",
                    **{key: settings[key] for key in ("batch_size", "block_size", "model", "revision", "max_length")}}
        if metadata["scores_sha256"] != file_hash(score_path) or any(
                metadata["config"][key] != value for key, value in expected.items()):
            raise ValueError(f"CE cache does not match this test experiment: {folder}")
        scored = unique(read_jsonl(score_path), "query_id")
        if scored.keys() != prefix.keys() or any(scored[qid]["first_stage"] != hits or
                set(scored[qid]["rerank_scores"]) != {did for did, _ in hits} for qid, hits in prefix.items()):
            raise ValueError(f"Wrong saved CE candidates: {folder}")
        signals[branch] = (metadata["scores_sha256"], scored)

    for name, plan in plans.items():
        rankings = {qid: plan.fuse(hits, {branch: signals[branch][1][qid]["rerank_scores"]
                                         for branch in plan.queries}) for qid, hits in candidates.items()}
        save_replay(output / name, queries, qrels, rankings, {"split": "test", "input_hashes": inputs,
                    "preset": config["presets"][name], "reranker": settings, "queries": plan.queries,
                    "source_scores_sha256": source["outputs"]["scores.jsonl"],
                    "reranker_scores_sha256": {branch: signals[branch][0] for branch in plan.queries}})


def report(config):
    output = Path(config["output"])
    names = (*METHODS, *config["hybrid"]["bm25_weights"], *config["presets"])
    lines = ["# Full and mixed test results", "", "| Query | Run | nDCG@10 | MRR@10 | Recall@100 |",
             "|---|---|---:|---:|---:|"]
    for variant in VARIANTS:
        for name in names:
            path = output / variant / name / "metrics.json"
            if path.is_file():
                macro = load(path)["macro"]
                values = " | ".join(f"{macro[k]:.4f}" for k in METRICS)
            else:
                values = "— | — | —"
            lines.append(f"| zh_{variant} | {name} | {values} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--variant", choices=(*VARIANTS, "both"), default="both")
    parser.add_argument("--phase", choices=("check", "retrieval", "rerank", "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    if args.phase != "check" and not args.allow_test:
        parser.error("test evaluation requires --allow-test")
    config = load(args.config)
    if config["split"] != "test":
        parser.error("expected a test config")
    for key in ("data", "variants", "lexical_index", "dense_index", "output"):
        config[key] = str((args.config.resolve().parent / config[key]).resolve())
    if args.device:
        config["device"] = args.device
    os.environ.setdefault("JAVA_HOME", str(Path(sys.prefix) / "lib/jvm"))
    os.environ.setdefault("OPENAI_API_KEY", "dummy")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    inputs, queries, qrels = inputs_for(config)
    print(f"Verified {len(queries)} test queries and both indexes", flush=True)
    if args.phase == "check":
        return
    if config["device"] == "cuda":
        import torch

        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use the GPU node/environment, or pass --device cpu.")
    for variant in VARIANTS if args.variant == "both" else (args.variant,):
        output = Path(config["output"]) / variant
        output.mkdir(parents=True, exist_ok=True)
        if args.phase in ("retrieval", "all"):
            retrieve(config, variant, output, inputs, queries, qrels)
            report(config)
        if args.phase in ("rerank", "all"):
            rerank(config, variant, output, inputs, queries, qrels)
            report(config)


if __name__ == "__main__":
    main()
