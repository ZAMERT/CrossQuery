"""Tune the BM25 weight using the saved v3 dev rankings."""

import argparse
import json
from pathlib import Path
from statistics import mean

from si650_retrieval.data import read_qrels
from si650_retrieval.evaluation import evaluate
from si650_retrieval.io import file_hash, read_jsonl
from si650_retrieval.retrieval import rrf


VARIANTS = ("full", "mixed", "natural")
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
RRF_C = 60
METRICS = ("nDCG@10", "MRR@10", "Recall@100")


def load_run(runs_dir, name, expected_inputs):
    path = runs_dir / name
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["config"]["split"] != "dev" or any(
        manifest["input_hashes"].get(key) != digest for key, digest in expected_inputs.items()
    ):
        raise ValueError(f"Run does not match the dev data or query variants: {path}")
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    return manifest, metrics


def score_variant(runs_dir, variant, queries, qrels, expected_inputs):
    name = f"hybrid_{variant}"
    manifest, hybrid_metrics = load_run(runs_dir, name, expected_inputs)
    config = manifest["config"]
    if (config.get("lexical_query") != f"mt_plain_{variant}" or config.get("dense_query") != f"zh_{variant}"
            or config.get("alpha") != 0.5 or config.get("rrf_c") != RRF_C or config.get("reranker")):
        raise ValueError(f"Unexpected settings for the saved hybrid run: {name}")

    scores_path = runs_dir / name / "scores.jsonl"
    if file_hash(scores_path) != manifest["outputs"]["scores.jsonl"]:
        raise ValueError(f"Saved ranks have changed: {scores_path}")
    rankings = {alpha: {} for alpha in ALPHAS}
    with scores_path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            qid = row["query_id"]
            if qid in rankings[0.5]:
                raise ValueError(f"Duplicate query in saved rankings: {qid}")
            for alpha in ALPHAS:
                # RRF still sees the full input rankings. The metrics use only the first 100 hits.
                rankings[alpha][qid] = rrf(row["lexical"], row["dense"], alpha=alpha, c=RRF_C, top_k=100)
            if [did for did, _ in rankings[0.5][qid]] != [did for did, _ in row["final"][:100]]:
                raise ValueError(f"RRF did not reproduce the original order for {qid} in {name}")
    if set(rankings[0.5]) != {q["query_id"] for q in queries}:
        raise ValueError(f"Saved rankings do not cover the dev split: {name}")

    results = {alpha: evaluate(queries, qrels, ranks)[0] for alpha, ranks in rankings.items()}
    references = {0.5: hybrid_metrics}
    for alpha, reference in ((0.0, f"dense_zh_{variant}"), (1.0, f"bm25_mt_{variant}")):
        _, references[alpha] = load_run(runs_dir, reference, expected_inputs)
    for alpha, metrics in references.items():
        if results[alpha]["macro"] != metrics["macro"] or results[alpha]["per_forum"] != metrics["per_forum"]:
            raise ValueError(f"RRF with alpha={alpha} did not reproduce the saved metrics for {variant}")
    return results, load_run(runs_dir, f"dense_mt_{variant}", expected_inputs)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/repro-v3/runs/dev"))
    parser.add_argument("--data", type=Path, default=Path("data/cqadupstack"))
    parser.add_argument("--variants", type=Path, default=Path("data/query_variants_v3_back.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/repro-v3/results/rrf_dev_summary.md"))
    args = parser.parse_args()

    queries = [q for q in read_jsonl(args.data / "queries.jsonl") if q["split"] == "dev"]
    qids = {q["query_id"] for q in queries}
    qrels = [row for row in read_qrels(args.data / "qrels.tsv") if row[0] in qids]
    expected_inputs = {name: file_hash(args.data / name) for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
    expected_inputs["variants"] = file_hash(args.variants)
    scores, mt_dense = {}, {}
    for variant in VARIANTS:
        scores[variant], mt_dense[variant] = score_variant(args.runs, variant, queries, qrels, expected_inputs)

    combined = {alpha: mean(scores[v][alpha]["macro"]["nDCG@10"] for v in VARIANTS) for alpha in ALPHAS}
    best = max(ALPHAS, key=combined.get)
    best_hybrid = max(ALPHAS[1:-1], key=combined.get)
    lines = ["# v3 dev RRF weight sweep", "",
             f"{len(queries)} dev queries. Each score averages the three forums equally. "
             f"The two branches are BM25 on the English back-translation and dense on the Chinese query. "
             f"RRF uses the existing top-1000 rankings with c={RRF_C}. Alpha is the BM25 weight.", "",
             "| Alpha | Full nDCG@10 | Mixed nDCG@10 | Natural nDCG@10 | Mean across variants |",
             "|---:|---:|---:|---:|---:|"]
    for alpha in ALPHAS:
        values = [scores[v][alpha]["macro"]["nDCG@10"] for v in VARIANTS]
        lines.append(f"| {alpha:.2f} | " + " | ".join(f"{value:.4f}" for value in (*values, combined[alpha])) + " |")
    lines.extend(["", f"Best overall alpha: **{best:.2f}**. Best setting using both branches: **{best_hybrid:.2f}**. "
                  "Weights are selected by the mean nDCG@10 across the three query variants. "
                  "Alpha 0 is direct dense and alpha 1 is translated BM25.", "",
                  "| Variant | System | nDCG@10 | MRR@10 | Recall@100 |", "|---|---|---:|---:|---:|"])
    for variant in VARIANTS:
        for label, metrics in (("Direct dense", scores[variant][0.0]),
                               (f"Hybrid, alpha={best_hybrid:.2f}", scores[variant][best_hybrid]),
                               ("Translated dense", mt_dense[variant])):
            values = " | ".join(f"{metrics['macro'][key]:.4f}" for key in METRICS)
            lines.append(f"| {variant} | {label} | {values} |")
    lines.extend(["", "The saved hybrid results at alpha 0.5 and the standalone endpoints were reproduced exactly."])
    report = "\n".join(lines) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
