"""Measure reranking ceilings on the saved v3 natural dev candidates."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from si650_retrieval.data import read_qrels
from si650_retrieval.io import file_hash, read_jsonl
from si650_retrieval.retrieval import rrf


CUTOFFS = (10, 20)
DEPTHS = (10, 20, 50, 100, 1000)


def read_run(runs, name, expected_inputs, qids, depth=None, alpha=None):
    folder = runs / name
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    if config["split"] != "dev" or any(manifest["input_hashes"].get(k) != v for k, v in expected_inputs.items()):
        raise ValueError(f"Run does not match the v3 dev inputs: {folder}")
    if config.get("reranker", {}).get("depth") != depth:
        raise ValueError(f"Unexpected rerank depth: {folder}")
    scores = folder / "scores.jsonl"
    if file_hash(scores) != manifest["outputs"]["scores.jsonl"]:
        raise ValueError(f"Saved rankings have changed: {scores}")
    original, final = {}, {}
    with scores.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            qid = row["query_id"]
            if qid in original:
                raise ValueError(f"Duplicate query in {scores}: {qid}")
            original[qid] = [did for did, _ in row["first_stage"]]
            ranking = row["final"] if alpha is None else rrf(row["lexical"], row["dense"], alpha=alpha, c=60)
            final[qid] = [did for did, _ in ranking]
    if set(original) != qids:
        raise ValueError(f"Run does not cover the dev queries: {folder}")
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    return original, final, metrics["macro"]["nDCG@10"]


def macro_ndcg(rankings, groups, relevant):
    def query_ndcg(qid, cutoff):
        positives = relevant[qid]
        dcg = sum(1 / math.log2(i + 2) for i, did in enumerate(rankings[qid][:cutoff]) if did in positives)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(cutoff, len(positives))))
        return dcg / ideal

    return {k: mean(mean(query_ndcg(qid, k) for qid in qids) for qids in groups.values()) for k in CUTOFFS}


def oracle_rankings(rankings, relevant, depth):
    # Move labeled positives to the front of the reranked prefix and leave the tail unchanged.
    return {qid: sorted(hits[:depth], key=lambda did: did not in relevant[qid]) + hits[depth:max(CUTOFFS)]
            for qid, hits in rankings.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/repro-v3/runs/dev"))
    parser.add_argument("--data", type=Path, default=Path("data/cqadupstack"))
    parser.add_argument("--variants", type=Path, default=Path("data/query_variants_v3_back.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/repro-v3/results/rerank_oracle_dev.md"))
    args = parser.parse_args()

    groups, relevant = defaultdict(list), defaultdict(set)
    for query in read_jsonl(args.data / "queries.jsonl"):
        if query["split"] == "dev":
            groups[query["forum"]].append(query["query_id"])
    qids = {qid for group in groups.values() for qid in group}
    for qid, did, grade in read_qrels(args.data / "qrels.tsv"):
        if qid in qids and grade > 0:
            relevant[qid].add(did)
    if not qids or set(relevant) != qids:
        raise ValueError("Each dev query must have at least one labeled positive")
    inputs = {name: file_hash(args.data / name) for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
    inputs["variants"] = file_hash(args.variants)

    base_name = "dense_mt_natural"
    _, base, stored = read_run(args.runs, base_name, inputs, qids)
    baseline = macro_ndcg(base, groups, relevant)
    if not math.isclose(baseline[10], stored, abs_tol=1e-12):
        raise ValueError("Baseline nDCG@10 did not match the saved result")

    lines = ["# Natural v3 dev reranking ceilings", "", f"{len(qids)} dev queries, three forums weighted equally. "
             "The oracle uses binary relevance labels to move known positives to the front of the candidate prefix. "
             "Documents outside that prefix keep their original order. "
             "The nDCG denominator uses all labeled positives for the query.", "",
             "| Depth | Actual nDCG@10 | Oracle nDCG@10 | Actual nDCG@20 | Oracle nDCG@20 | Queries with a positive in the prefix |",
             "|---:|---:|---:|---:|---:|---:|",
             f"| No reranking | {baseline[10]:.4f} | — | {baseline[20]:.4f} | — | — |"]
    for depth in DEPTHS:
        oracle = macro_ndcg(oracle_rankings(base, relevant, depth), groups, relevant)
        covered = sum(bool(relevant[qid].intersection(hits[:depth])) for qid, hits in base.items())
        actual10 = actual20 = "—"
        if depth < 1000:
            original, ranked, stored = read_run(args.runs, f"{base_name}_rr{depth}", inputs, qids, depth=depth)
            prefix = max(depth, *CUTOFFS)
            if any(original[qid][:prefix] != base[qid][:prefix] for qid in qids):
                raise ValueError(f"Rerank depth {depth} used different candidates in the evaluated prefix")
            actual = macro_ndcg(ranked, groups, relevant)
            if not math.isclose(actual[10], stored, abs_tol=1e-12) or any(actual[k] > oracle[k] + 1e-12 for k in CUTOFFS):
                raise ValueError(f"Unexpected nDCG at rerank depth {depth}")
            actual10, actual20 = f"{actual[10]:.4f}", f"{actual[20]:.4f}"
        lines.append(f"| {depth} | {actual10} | {oracle[10]:.4f} | {actual20} | {oracle[20]:.4f} | {covered}/{len(qids)} |")

    lines.extend(["", "| First stage, natural queries | Top 20 oracle nDCG@10 | Top 20 oracle nDCG@20 |",
                  "|---|---:|---:|"])
    for label, name, alpha in (("Translated dense", base_name, None), ("Direct Chinese dense", "dense_zh_natural", None),
                               ("Translated BM25", "bm25_mt_natural", None), ("Hybrid RRF (alpha 0.25)", "hybrid_natural", 0.25)):
        _, ranks, _ = read_run(args.runs, name, inputs, qids, alpha=alpha)
        ndcg = macro_ndcg(oracle_rankings(ranks, relevant, 20), groups, relevant)
        lines.append(f"| {label} | {ndcg[10]:.4f} | {ndcg[20]:.4f} |")

    report = "\n".join(lines) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
