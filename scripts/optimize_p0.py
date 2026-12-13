"""Run the three offline v3 dev optimization experiments on saved rankings."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from si650_retrieval.data import read_qrels
from si650_retrieval.evaluation import evaluate
from si650_retrieval.io import file_hash, read_jsonl
from si650_retrieval.retrieval import rrf


DEPTHS = (10, 20, 50, 100)
WEIGHTS = tuple(i / 20 for i in range(21))
CONSTANTS = (1, 10, 30, 60)
ORACLE_DEPTHS = (20, 50, 100, 1000)
DISCOUNTS = tuple(sum(1 / math.log2(i + 2) for i in range(k)) for k in range(11))
METRICS = ("nDCG@10", "MRR@10", "Recall@100")


def load_run(runs, name, inputs, qids):
    folder = runs / name
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["config"]["split"] != "dev" or any(manifest["input_hashes"].get(k) != v for k, v in inputs.items()):
        raise ValueError(f"Run does not match the dev experiment inputs: {folder}")
    path = folder / "scores.jsonl"
    if file_hash(path) != manifest["outputs"]["scores.jsonl"]:
        raise ValueError(f"Saved scores have changed: {path}")
    rows = read_jsonl(path)
    if len(rows) != len(qids) or {r["query_id"] for r in rows} != qids:
        raise ValueError(f"Run does not contain exactly one result per dev query: {folder}")
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    return rows, manifest, metrics


def min_max(scores):
    low, high = min(scores), max(scores)
    return [(s - low) / (high - low) if high > low else 0.0 for s in scores]


def score_fusion(docs, dense, reranker, weight):
    weighted = [(did, weight * s + (1 - weight) * t) for did, s, t in zip(docs, dense, reranker)]
    # The input follows the dense order, which is also the reranker's tie-break order.
    return sorted(weighted, key=lambda hit: -hit[1])


def rerank_sweep(runs, inputs, queries, qrels, baseline, dense_manifest):
    qids = set(baseline)
    dense_macro = evaluate(queries, qrels, baseline)[0]["macro"]
    results = []
    shared_settings = None
    for depth in DEPTHS:
        rows, manifest, metrics = load_run(runs, f"dense_mt_natural_rr{depth}", inputs, qids)
        config = manifest["config"]
        reranker = config.get("reranker", {})
        settings = {k: v for k, v in reranker.items() if k != "depth"}
        if (config.get("method") != "dense" or config.get("dense_query") != "mt_plain_natural"
                or manifest["indexes"] != dense_manifest["indexes"] or reranker.get("query") != "zh_natural"
                or reranker.get("depth") != depth):
            raise ValueError(f"Mismatched reranker configuration at depth {depth}")
        if shared_settings is not None and settings != shared_settings:
            raise ValueError(f"Reranker settings differ beyond depth at depth {depth}")
        shared_settings = settings

        candidates = {}
        for row in rows:
            qid, original, final = row["query_id"], row["first_stage"], row["final"]
            head, reranked = original[:depth], final[:depth]
            tail = original[depth:100]
            docs = [d for d, _ in head]
            rerank_scores = row["rerank_scores"]
            if ([d for d, _ in original[:100]] != [d for d, _ in baseline[qid][:100]]
                    or set(rerank_scores) != set(docs) or sorted(head) != sorted(reranked)
                    or original[depth:] != final[depth:]):
                raise ValueError(f"Mismatched candidate ranks or scores for {qid} at depth {depth}")
            candidates[qid] = (docs, head, reranked, tail,
                               min_max([s for _, s in head]), min_max([rerank_scores[d] for d in docs]))
        del rows

        for method, constant in [("minmax_score", None), *(("rerank_rrf", c) for c in CONSTANTS)]:
            for weight in WEIGHTS:
                rankings = {}
                for qid, (docs, original, reordered, tail, dense, rerank) in candidates.items():
                    if constant is None:
                        head = score_fusion(docs, dense, rerank, weight)
                    else:
                        head = rrf(original, reordered, alpha=weight, c=constant, top_k=depth)
                    if weight in (0.0, 1.0):
                        expected = reordered if weight == 0.0 else original
                        if [d for d, _ in head] != [d for d, _ in expected]:
                            raise ValueError(f"{method} endpoint {weight} changed {qid} at depth {depth}")
                    rankings[qid] = head + tail
                macro = evaluate(queries, qrels, rankings)[0]["macro"]
                if (weight == 0.0 and macro != metrics["macro"]) or (weight == 1.0 and macro != dense_macro):
                    raise ValueError(f"{method} did not reproduce the saved metrics at depth {depth}")
                results.append({"method": method, "depth": depth, "c": constant, "weight": weight, **macro,
                                "latency_ms": metrics["latency"]["mean_ms"]})
    return results


def candidate_metrics(rankings, groups, relevant):
    per_forum = []
    for qids in groups.values():
        forum = defaultdict(list)
        for qid in qids:
            positives = relevant[qid]
            for depth in ORACLE_DEPTHS:
                hits = sum(did in positives for did, _ in rankings[qid][:depth])
                forum[f"Recall@{depth}"].append(hits / len(positives))
                forum[f"Oracle nDCG@10 d{depth}"].append(DISCOUNTS[min(10, hits)] / DISCOUNTS[min(10, len(positives))])
        per_forum.append({metric: mean(values) for metric, values in forum.items()})
    return {metric: mean(scores[metric] for scores in per_forum) for metric in per_forum[0]}


def dual_sweep(zh, mt, en, queries, qrels, groups, relevant):
    results = []
    for weight in WEIGHTS:
        rankings = {qid: rrf(zh[qid], mt[qid], alpha=weight, c=60, top_k=1000) for qid in zh}
        if weight in (0.0, 1.0):
            expected = mt if weight == 0.0 else zh
            if any([did for did, _ in ranks] != [did for did, _ in expected[qid]] for qid, ranks in rankings.items()):
                raise ValueError(f"Dual-language RRF did not reproduce the endpoint {weight}")
        results.append({"method": "zh_mt_rrf", "c": 60, "weight": weight,
                        **evaluate(queries, qrels, rankings)[0]["macro"], **candidate_metrics(rankings, groups, relevant)})
    results.append({"method": "dense_en_reference", **evaluate(queries, qrels, en)[0]["macro"],
                    **candidate_metrics(en, groups, relevant)})
    return results


def complementarity(zh, mt, groups, relevant):
    for depth in ORACLE_DEPTHS:
        coverage, overlap = Counter(), []
        forum_union = []
        for qids in groups.values():
            recall = []
            for qid in qids:
                zh_ids = {d for d, _ in zh[qid][:depth]}
                mt_ids = {d for d, _ in mt[qid][:depth]}
                positives = relevant[qid]
                zh_pos, mt_pos = zh_ids & positives, mt_ids & positives
                coverage[bool(zh_pos), bool(mt_pos)] += 1
                recall.append(len(zh_pos | mt_pos) / len(positives))
                overlap.append(len(zh_ids & mt_ids))
            forum_union.append(mean(recall))
        yield depth, coverage, mean(overlap), mean(forum_union)


def best(rows):
    return max(rows, key=lambda r: (r["nDCG@10"], -r.get("depth", 0), -r.get("weight", 0)))


def make_report(rerank, dual, complement, query_count):
    minmax = [r for r in rerank if r["method"] == "minmax_score"]
    rank_rrf = [r for r in rerank if r["method"] == "rerank_rrf"]
    c60 = [r for r in rank_rrf if r["c"] == 60]
    lines = ["# P0 offline optimization on natural v3 dev", "",
             f"{query_count} dev queries, three forums weighted equally, binary qrels. "
             "Weights are searched from 0 to 1 in steps of 0.05. All runs use cached candidates and model scores.", "",
             "## Min-Max score fusion and rerank RRF", "",
             "Score fusion normalizes dense and reranker scores separately per query within the reranked prefix. "
             "Constant scores map to zero and ties keep the dense order. Positions beyond the prefix remain unchanged. "
             "Weight 0 reproduces reranker-only and weight 1 reproduces dense-only for every depth and constant.", "",
             "| Depth | Best Min-Max nDCG@10 | Dense weight | Best RRF nDCG@10 | Dense weight | RRF c |", "|---:|---:|---:|---:|---:|---:|"]
    for depth in DEPTHS:
        a = best(r for r in minmax if r["depth"] == depth)
        b = best(r for r in rank_rrf if r["depth"] == depth)
        lines.append(f"| {depth} | {a['nDCG@10']:.4f} | {a['weight']:.0%} | {b['nDCG@10']:.4f} | {b['weight']:.0%} | {b['c']} |")
    lines.extend(["", "| RRF c | Best depth | Dense weight | nDCG@10 | MRR@10 |", "|---:|---:|---:|---:|---:|"])
    for c in CONSTANTS:
        r = best(row for row in rank_rrf if row["c"] == c)
        lines.append(f"| {c} | {r['depth']} | {r['weight']:.0%} | {r['nDCG@10']:.4f} | {r['MRR@10']:.4f} |")
    reference = next(r for r in c60 if r["depth"] == 50 and r["weight"] == 0.4)
    lines.extend(["", f"The previous RRF setting (top 50, dense weight 40%, c=60) reproduces nDCG@10 **{reference['nDCG@10']:.4f}**.", "",
                  "## Dual-language dense candidates", "",
                  "Dual-language RRF uses c=60, with the listed weight on direct Chinese dense and the rest on translated dense. "
                  "The merged list is capped at 1,000 documents. English uses the original English query and the same dense index.", "",
                  "| Run | nDCG@10 | MRR@10 | Recall@20 | Recall@50 | Recall@100 | Oracle d20 | Oracle d50 | Oracle d100 | Oracle d1000 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    variants = dual[:-1]
    winner = best(variants)
    rows = [("Translated dense", variants[0]), ("Direct Chinese dense", variants[-1]),
            (f"Best fused nDCG@10 ({winner['weight']:.0%} Chinese)", winner), ("English dense reference", dual[-1])]
    quality = ("nDCG@10", "MRR@10", "Recall@20", "Recall@50", "Recall@100")
    oracle = tuple(f"Oracle nDCG@10 d{d}" for d in ORACLE_DEPTHS)
    for label, row in rows:
        scores = " | ".join(f"{row[key]:.4f}" for key in (*quality, *oracle))
        lines.append(f"| {label} | {scores} |")
    lines.extend(["", "| Candidate depth | Best Chinese weight by oracle | Best dual oracle nDCG@10 | Gain over translated dense |",
                  "|---:|---:|---:|---:|"])
    for depth, key in zip(ORACLE_DEPTHS, oracle):
        upper = max(variants, key=lambda r: r[key])
        lines.append(f"| {depth} | {upper['weight']:.0%} | {upper[key]:.4f} | {upper[key] - variants[0][key]:+.4f} |")
    lines.extend(["", "The next table counts queries with at least one labeled relevant document in each branch's prefix. "
                  "Union recall uses the deduplicated union of both prefixes, before imposing any fixed-size RRF cutoff.", "",
                  "| Per-branch depth | Both hit | Chinese only | Translated only | Neither hit | Mean shared documents | Union recall |",
                  "|---:|---:|---:|---:|---:|---:|---:|"])
    for depth, counts, overlap, recall in complement:
        lines.append(f"| {depth} | {counts[True, True]} | {counts[True, False]} | {counts[False, True]} | "
                     f"{counts[False, False]} | {overlap:.1f} | {recall:.4f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/repro-v3/runs/dev"))
    parser.add_argument("--data", type=Path, default=Path("data/cqadupstack"))
    parser.add_argument("--variants", type=Path, default=Path("data/query_variants_v3_back.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/repro-v3/results/p0_optimization_dev.md"))
    args = parser.parse_args()

    queries = [q for q in read_jsonl(args.data / "queries.jsonl") if q["split"] == "dev"]
    qids = {q["query_id"] for q in queries}
    qrels = [row for row in read_qrels(args.data / "qrels.tsv") if row[0] in qids]
    groups, relevant = defaultdict(list), defaultdict(set)
    for query in queries:
        groups[query["forum"]].append(query["query_id"])
    for qid, did, grade in qrels:
        if grade > 0:
            relevant[qid].add(did)
    if not qids or set(relevant) != qids:
        raise ValueError("Each dev query must have at least one labeled positive")

    inputs = {name: file_hash(args.data / name) for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
    variant_inputs = {**inputs, "variants": file_hash(args.variants)}
    mt, zh, en = {}, {}, {}
    dense_manifest = None
    for name, query_field, ranks, expected in (
        ("dense_mt_natural", "mt_plain_natural", mt, variant_inputs),
        ("dense_zh_natural", "zh_natural", zh, variant_inputs), ("dense_en", "en_orig", en, inputs),
    ):
        rows, manifest, metrics = load_run(args.runs, name, expected, qids)
        config = manifest["config"]
        if config["method"] != "dense" or config.get("reranker") or config.get("dense_query") != query_field:
            raise ValueError(f"Unexpected dense configuration: {name}")
        if dense_manifest is None:
            dense_manifest = manifest
        elif dense_manifest["indexes"] != manifest["indexes"]:
            raise ValueError(f"Dense index differs from the translated run: {name}")
        ranks.update({r["query_id"]: r["final"] for r in rows})
        if evaluate(queries, qrels, ranks)[0]["macro"] != metrics["macro"]:
            raise ValueError(f"Reading the saved rankings did not reproduce the metrics: {name}")
    del rows

    rerank = rerank_sweep(args.runs, variant_inputs, queries, qrels, mt, dense_manifest)
    dual = dual_sweep(zh, mt, en, queries, qrels, groups, relevant)
    report = make_report(rerank, dual, complementarity(zh, mt, groups, relevant), len(queries))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    csv_path = args.output.with_suffix(".csv")
    fields = list(dict.fromkeys(key for row in (*rerank, *dual) for key in row))
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows((*rerank, *dual))
    print(report, end="")


if __name__ == "__main__":
    main()
