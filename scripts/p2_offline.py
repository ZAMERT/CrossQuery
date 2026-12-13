"""Run the bounded P2.1 score-scale and P2.2 candidate-fusion diagnostics."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cache_p1_reranker import saved_run
from evaluate_p1 import CandidatePool, matrix_from_rows, normalize, open_cache, paired_interval, rank_minmax
from optimize_p0 import ORACLE_DEPTHS, candidate_metrics
from si650_retrieval.data import read_qrels
from si650_retrieval.evaluation import evaluate
from si650_retrieval.io import file_hash, read_jsonl, write_json
from si650_retrieval.retrieval import rrf


# Previously selected dev operating points, without another parameter search.
SETTINGS = {"fast": (20, (0.40, 0.60, 0.0)), "balanced": (20, (0.30, 0.45, 0.25)),
            "quality": (50, (0.40, 0.45, 0.15)), "zh_p0": (100, (0.55, 0.45, 0.0)),
            "en_p1": (20, (0.30, 0.0, 0.70)), "en_fixed_p0": (100, (0.55, 0.0, 0.45))}


def inverse_sigmoid(scores):
    if np.any((scores <= 0) | (scores >= 1)):
        raise ValueError("Saturated Chinese CE scores cannot be inverted")
    return np.log(scores) - np.log1p(-scores)


def run(args):
    queries = [q for q in read_jsonl(args.data / "queries.jsonl") if q["split"] == "dev"]
    qids = [q["query_id"] for q in queries]
    ids = set(qids)
    forums = np.array([q["forum"] for q in queries])
    groups, relevant = defaultdict(list), defaultdict(set)
    for row in queries:
        groups[row["forum"]].append(row["query_id"])
    qrels = [r for r in read_qrels(args.data / "qrels.tsv") if r[0] in ids]
    for qid, did, grade in qrels:
        if grade > 0:
            relevant[qid].add(did)
    inputs = {k: file_hash(args.data / k) for k in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
    p1_inputs = {**inputs, "variants": file_hash(args.plain)}
    source, rows = saved_run(args.runs, "dense_mt_natural", p1_inputs, ids)
    plain = {r["query_id"]: r["first_stage"] for r in rows}
    pool = CandidatePool({q: hits[:100] for q, hits in plain.items()}, qids, relevant, forums)
    del rows
    zh_by_depth, zh_sources = {}, {}
    for depth in sorted({depth for depth, _ in SETTINGS.values()}):
        name = f"dense_mt_natural_rr{depth}"
        manifest, rows = saved_run(args.runs, name, p1_inputs, ids)
        model = manifest["config"]["reranker"]
        if model["query"] != "zh_natural" or model["depth"] != depth or manifest["indexes"] != source["indexes"]:
            raise ValueError(f"Incompatible Chinese CE source: {name}")
        zh_by_depth[depth] = matrix_from_rows(rows, pool)
        zh_sources[depth] = manifest["outputs"]["scores.jsonl"]
    del rows
    en_sigmoid, en_meta = open_cache(args.p1_cache, "translated_en", source, p1_inputs, model, pool)
    en_raw = matrix_from_rows([{**r, "rerank_scores": r["rerank_logits"]}
                               for r in read_jsonl(args.p1_cache / "translated_en/scores.jsonl")], pool)
    inversion_error = float(np.abs(inverse_sigmoid(en_sigmoid) - en_raw).max())
    raw_rows, comparisons = [], {}
    for name, (depth, weights) in SETTINGS.items():
        dense = normalize(pool.dense[:, :depth])
        zh = zh_by_depth[depth]
        results = {}
        for scale, z, e in (("sigmoid", zh, en_sigmoid[:, :depth]),
                            ("logit", inverse_sigmoid(zh), en_raw[:, :depth])):
            order = rank_minmax(dense, normalize(z), normalize(e), weights)
            metrics = pool.measure(order)
            results[scale] = metrics
            raw_rows.extend({"configuration": name, "score_scale": scale, "query_id": qid, "forum": forum,
                             **dict(zip(("nDCG@10", "MRR@10", "Recall@100"), row))}
                            for qid, forum, row in zip(qids, forums, metrics))
        delta, low, high = paired_interval(results["logit"][:, 0] - results["sigmoid"][:, 0], pool.groups)
        comparisons[name] = {"depth": depth, "weights": weights,
                             **{scale: pool.macro(metrics) for scale, metrics in results.items()},
                             "delta": delta, "paired_interval": (low, high)}

    candidate_inputs = {**inputs, "variants": file_hash(args.p2_variants)}
    tech_meta, rows = saved_run(args.p2_runs, "mt_technical_natural", candidate_inputs, ids)
    if tech_meta["indexes"] != source["indexes"]:
        raise ValueError("Plain and Technical-aware used different indexes")
    technical = {r["query_id"]: r["first_stage"] for r in rows}
    blends, blend_rows = [], []
    for technical_weight in (0, 0.25, 0.5, 0.75, 1):
        fused = {q: rrf(technical[q], plain[q], alpha=technical_weight, c=60, top_k=1000) for q in qids}
        if technical_weight in (0, 1):
            endpoint = technical if technical_weight else plain
            if any([did for did, _ in fused[q]] != [did for did, _ in endpoint[q]] for q in qids):
                raise ValueError(f"RRF endpoint differs from its original ranking: {technical_weight}")
        summary, per_query = evaluate(queries, qrels, fused)
        blends.append({"technical_weight": technical_weight, **summary["macro"],
                       **candidate_metrics(fused, groups, relevant)})
        for row in per_query:
            oracle = candidate_metrics(fused, {row["forum"]: [row["query_id"]]}, relevant)
            blend_rows.append({"technical_weight": technical_weight, **row, **oracle})

    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "offline.json", {"queries": len(qids), "split": "dev", "score_scale": comparisons,
               "english_inverse_sigmoid_max_logit_error": inversion_error, "chinese_score_sources": zh_sources,
               "english_score_source": en_meta["scores_sha256"], "input_hashes": p1_inputs, "candidate_fusion_c": 60,
               "technical_runs_sha256": tech_meta["outputs"]["scores.jsonl"], "candidate_fusion": blends})
    for name, records in (("score_scale", raw_rows), ("candidate_fusion", blend_rows)):
        with (args.output / f"{name}_per_query.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    lines = ["# P2 offline checks", "", "Score-scale comparison on the six existing dev settings. Chinese logits are reconstructed from "
             "unsaturated FP32 sigmoid values; English logits come from the model cache. No CE inference was used.", "",
             "| Config | Depth | Sigmoid nDCG@10 | Logit nDCG@10 | Δ | 95% paired interval |", "|---|---:|---:|---:|---:|---|"]
    for name, r in comparisons.items():
        lo, hi = r["paired_interval"]
        lines.append(f"| {name} | {r['depth']} | {r['sigmoid']['nDCG@10']:.4f} | {r['logit']['nDCG@10']:.4f} | {r['delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines.extend(["", "Plain + Technical-aware candidate fusion, c=60, top 1,000 deduplicated candidates.", "",
                  "| Technical weight | nDCG@10 | Recall@50 | " + " | ".join(f"Oracle d{d}" for d in ORACLE_DEPTHS) + " |",
                  "|---:|---:|---:|" + "---:|" * len(ORACLE_DEPTHS)])
    for r in blends:
        upper = " | ".join(f"{r[f'Oracle nDCG@10 d{d}']:.4f}" for d in ORACLE_DEPTHS)
        lines.append(f"| {r['technical_weight']:.0%} | {r['nDCG@10']:.4f} | {r['Recall@50']:.4f} | {upper} |")
    report = "\n".join(lines) + "\n"
    (args.output / "offline.md").write_text(report, encoding="utf-8")
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/cqadupstack"))
    parser.add_argument("--runs", type=Path, default=Path("runs/repro-v3/runs/dev"))
    parser.add_argument("--plain", type=Path, default=Path("data/query_variants_v3_back.jsonl"))
    parser.add_argument("--p1-cache", type=Path, default=Path("runs/repro-v3/p1/cache"))
    parser.add_argument("--p2-runs", type=Path, default=Path("runs/repro-v3/p2/runs"))
    parser.add_argument("--p2-variants", type=Path, default=Path("runs/repro-v3/p2/translation/variants.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/repro-v3/p2/final"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
