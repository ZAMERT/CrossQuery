"""Fuse the original dense and reranked orders from saved dev runs."""

import argparse
import json
from pathlib import Path

from si650_retrieval.data import read_qrels
from si650_retrieval.evaluation import evaluate
from si650_retrieval.io import file_hash, read_jsonl
from si650_retrieval.retrieval import rrf


DENSE_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
FINE_WEIGHTS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35,
                0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0)
DEPTHS = (10, 20, 50, 100)
RRF_C = 60
METRICS = ("nDCG@10", "MRR@10", "Recall@100")


def fuse_run(run, inputs, queries, qrels, weights):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    reranker = config.get("reranker")
    if config["split"] != "dev" or config["method"] != "dense" or not reranker:
        raise ValueError(f"Expected a dense dev run with a reranker: {run}")
    if any(manifest["input_hashes"].get(name) != digest for name, digest in inputs.items()):
        raise ValueError(f"Data differs from the saved run: {run}")

    scores = run / "scores.jsonl"
    if file_hash(scores) != manifest["outputs"]["scores.jsonl"]:
        raise ValueError(f"Saved rankings have changed: {scores}")

    depth = reranker.get("depth", 100)
    rankings = {weight: {} for weight in weights}
    dense_prefixes = {}
    with scores.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            qid = row["query_id"]
            if qid in dense_prefixes:
                raise ValueError(f"Duplicate query: {qid}")
            original, reordered = row["first_stage"], row["final"]
            if original[depth:] != reordered[depth:] or sorted(original[:depth]) != sorted(reordered[:depth]):
                raise ValueError(f"Reranking changed the candidate pool or moved documents outside the prefix: {qid}")
            dense_prefixes[qid] = [did for did, _ in original[:100]]
            # The identical tail beyond this prefix cannot affect any of the metrics.
            prefix = max(depth, 100)
            for weight in weights:
                rankings[weight][qid] = rrf(original[:prefix], reordered[:prefix], alpha=weight, c=RRF_C, top_k=100)
    if set(dense_prefixes) != {q["query_id"] for q in queries}:
        raise ValueError("Saved rankings do not cover the dev queries")

    results = {w: evaluate(queries, qrels, runs)[0]["macro"] for w, runs in rankings.items()}
    stored = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    if results[0.0] != stored["macro"]:
        raise ValueError(f"The reranker-only endpoint did not reproduce the saved metrics: {run}")
    return results, manifest, dense_prefixes, stored["latency"]["mean_ms"]


def single_report(result, config, query_count):
    depth = config["reranker"].get("depth", 100)
    best = max(result, key=lambda w: result[w]["nDCG@10"])
    lines = ["# Dense + reranker RRF on v3 dev", "",
             f"Source run: `{config['run_id']}`. {query_count} dev queries, three forums weighted equally. "
             f"The inputs are the original dense order and the order after reranking the first {depth} candidates. "
             f"Both rankings contain the same documents and agree beyond position {depth}. RRF uses c={RRF_C}. "
             "Weight 0 keeps the reranker order and weight 1 keeps the dense order.", "",
             "| Dense weight | Reranker weight | nDCG@10 | MRR@10 | Recall@100 |", "|---:|---:|---:|---:|---:|"]
    for weight, scores in result.items():
        values = " | ".join(f"{scores[key]:.4f}" for key in METRICS)
        lines.append(f"| {weight:.2f} | {1 - weight:.2f} | {values} |")
    lines.extend(["", f"Best dense weight by nDCG@10: **{best:.2f}**."])
    return lines


def grid_report(results, latency, query_count):
    def ndcg(depth, weight):
        return results[depth][weight]["nDCG@10"]

    lines = ["# Dense + reranker RRF grid on v3 dev", "",
             f"{query_count} natural dev queries, three forums weighted equally. "
             f"RRF combines the original dense rank and the post-reranking rank with c={RRF_C}. "
             "A dense weight of 0 means reranker only, and 1 means dense only. "
             "All settings use saved rankings without additional model inference.", "",
             "## Coarse grid (nDCG@10 at 20 settings)", "",
             "| Depth | " + " | ".join(f"{w:.0%}" for w in DENSE_WEIGHTS) + " |",
             "|---:|" + "---:|" * len(DENSE_WEIGHTS)]
    for depth in DEPTHS:
        lines.append(f"| {depth} | " + " | ".join(f"{ndcg(depth, w):.4f}" for w in DENSE_WEIGHTS) + " |")

    lines.extend(["", "## Fine grid (nDCG@10 at 64 settings)", "",
                  "| Dense weight | Top 10 | Top 20 | Top 50 | Top 100 |", "|---:|---:|---:|---:|---:|"])
    for weight in FINE_WEIGHTS:
        lines.append(f"| {weight:.0%} | " + " | ".join(f"{ndcg(d, weight):.4f}" for d in DEPTHS) + " |")

    best = {depth: max(results[depth], key=lambda weight: ndcg(depth, weight)) for depth in DEPTHS}
    best_depth = max(DEPTHS, key=lambda depth: ndcg(depth, best[depth]))
    lines.extend(["", "## Best setting at each depth across both grids", "",
                  "| Depth | Dense weight | nDCG@10 | MRR@10 | Recall@100 | Mean latency before fusion (ms) |",
                  "|---:|---:|---:|---:|---:|---:|"])
    for depth, weight in best.items():
        scores = " | ".join(f"{results[depth][weight][key]:.4f}" for key in METRICS)
        lines.append(f"| {depth} | {weight:.0%} | {scores} | {latency[depth]:.1f} |")
    lines.extend(["", f"Best nDCG@10: **top {best_depth}, {best[best_depth]:.0%} dense weight**. "
                  "In the case of a tie, the smaller depth and dense weight come first."])
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/repro-v3/runs/dev/dense_mt_natural_rr20"))
    parser.add_argument("--grid", action="store_true", help="Sweep the four natural rerank depths in the run's parent")
    parser.add_argument("--data", type=Path, default=Path("data/cqadupstack"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    inputs = {name: file_hash(args.data / name) for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
    queries = [q for q in read_jsonl(args.data / "queries.jsonl") if q["split"] == "dev"]
    qids = {q["query_id"] for q in queries}
    qrels = [row for row in read_qrels(args.data / "qrels.tsv") if row[0] in qids]
    if args.grid:
        weights = sorted(set(DENSE_WEIGHTS) | set(FINE_WEIGHTS))
        results, latency = {}, {}
        baseline = None
        for depth in DEPTHS:
            run = args.run.parent / f"dense_mt_natural_rr{depth}"
            results[depth], manifest, candidates, latency[depth] = fuse_run(run, inputs, queries, qrels, weights)
            config = manifest["config"]
            if (config.get("dense_query") != "mt_plain_natural" or config["reranker"].get("query") != "zh_natural"
                    or config["reranker"].get("depth") != depth):
                raise ValueError(f"Unexpected natural reranker configuration: {run}")
            reranker_settings = {k: v for k, v in config["reranker"].items() if k != "depth"}
            signature = (manifest["input_hashes"], manifest["indexes"], reranker_settings, candidates, results[depth][1.0])
            if baseline is None:
                baseline = signature
            elif signature != baseline:
                raise ValueError(f"Grid runs do not share the same inputs, model settings and top-100 candidates: {run}")
        lines = grid_report(results, latency, len(queries))
    else:
        result, manifest, _, _ = fuse_run(args.run, inputs, queries, qrels, DENSE_WEIGHTS)
        lines = single_report(result, manifest["config"], len(queries))

    filename = "dense_rerank_rrf_grid_dev.md" if args.grid else "dense_rerank_rrf_dev.md"
    output = args.output or (Path("runs/repro-v3/results") / filename)
    report = "\n".join(lines) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
