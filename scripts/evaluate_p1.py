"""Evaluate the P1 reranking and fusion experiments from pinned dev caches."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from cache_p1_reranker import DEPTH, TASKS, saved_run
from si650_retrieval.data import read_qrels
from si650_retrieval.io import file_hash, read_jsonl, write_json


DEPTHS = (10, 20, 50, 100)
WEIGHTS = range(0, 101, 5)
CONSTANTS = (1, 10, 30, 60)
SYSTEMS = ("chinese_ce", "translated_en", "english_reference")
METRICS = ("nDCG@10", "MRR@10", "Recall@100")
DISCOUNTS = 1 / np.log2(np.arange(2, 12))


def normalize(values):
    low = values.min(axis=1, keepdims=True)
    span = values.max(axis=1, keepdims=True) - low
    return np.divide(values - low, span, out=np.zeros_like(values), where=span > 0)


class CandidatePool:
    def __init__(self, candidates, qids, qrels, forums):
        self.qids = qids
        self.groups = [np.flatnonzero(forums == forum) for forum in sorted(set(forums))]
        self.docs = np.array([[did for did, _ in candidates[qid]] for qid in qids])
        self.dense = np.array([[score for _, score in candidates[qid]] for qid in qids])
        self.relevant = np.array([[did in qrels[qid] for did in docs] for qid, docs in zip(qids, self.docs)])
        self.ideal = np.cumsum(DISCOUNTS)[[min(10, len(qrels[qid])) - 1 for qid in qids]]
        self.recall = self.relevant.sum(axis=1) / np.array([len(qrels[qid]) for qid in qids])

    def measure(self, order):
        labels = np.take_along_axis(self.relevant, order[:, :10], axis=1)
        return np.column_stack(((labels * DISCOUNTS).sum(axis=1) / self.ideal,
                                (labels / np.arange(1, 11)).max(axis=1), self.recall))

    def macro(self, metrics):
        return dict(zip(METRICS, np.array([metrics[group].mean(axis=0) for group in self.groups]).mean(axis=0)))


def rank_minmax(dense, zh, en, weights):
    dw, zw, ew = weights
    return np.argsort(-(dw * dense + zw * zh + ew * en), axis=1, kind="stable")


def rank_rrf(dense_rank, ce_rank, doc_order, weight, c):
    fused = weight / (c + dense_rank) + (1 - weight) / (c + ce_rank)
    in_doc_order = np.take_along_axis(fused, doc_order, axis=1)
    return np.take_along_axis(doc_order, np.argsort(-in_doc_order, axis=1, kind="stable"), axis=1)


def matrix_from_rows(rows, pool):
    by_id = {r["query_id"]: r for r in rows}
    values = []
    depth = len(rows[0]["rerank_scores"])
    for qid, row_docs in zip(pool.qids, pool.docs):
        row = by_id[qid]
        docs = list(row_docs[:depth])
        if [did for did, _ in row["first_stage"][:depth]] != docs or set(row["rerank_scores"]) != set(docs):
            raise ValueError(f"Scored candidates differ from the dense pool: {qid}")
        values.append([row["rerank_scores"][did] for did in docs])
    matrix = np.asarray(values, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite reranker scores")
    return matrix


def open_cache(cache, label, source, expected, reranker, pool):
    path = cache / label
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    scores = path / "scores.jsonl"
    if (config["source_scores_sha256"] != source["outputs"]["scores.jsonl"] or config["input_hashes"] != expected
            or config["query_field"] != TASKS[label][1] or config["depth"] != DEPTH
            or any(config[k] != reranker[k] for k in ("model", "revision", "max_length"))
            or config["activation"] != "Sigmoid" or config["dtype"] != "torch.float32"
            or manifest["scores_sha256"] != file_hash(scores)):
        raise ValueError(f"Incompatible score cache: {path}")
    rows = read_jsonl(scores)
    if len(rows) != len(pool.qids) or {r["query_id"] for r in rows} != set(pool.qids):
        raise ValueError(f"Incomplete score cache: {path}")
    for row in rows:
        if set(row["rerank_logits"]) != set(row["rerank_scores"]):
            raise ValueError(f"Missing raw logits in {path}")
    if manifest["pair_count"] != len(pool.qids) * DEPTH:
        raise ValueError(f"Unexpected pair count in {path}")
    return matrix_from_rows(rows, pool), manifest


def metric_mismatch(actual, expected):
    return any(abs(actual[k] - expected[k]) > 1e-12 for k in METRICS)


def describe_changes(pool, pure, blend, depth, rows, system, selection):
    before = pool.measure(pure)[:, 0]
    after = pool.measure(blend)[:, 0]
    deltas = after - before
    for i, qid in enumerate(pool.qids):
        pure_pos = set(pure[i, :10][pool.relevant[i, pure[i, :10]]])
        blend_pos = set(blend[i, :10][pool.relevant[i, blend[i, :10]]])
        lost, gained = pure_pos - blend_pos, blend_pos - pure_pos
        if not lost and not gained and abs(deltas[i]) <= 1e-12:
            continue
        baseline_rank = np.argsort(pure[i]) + 1
        fusion_rank = np.argsort(blend[i]) + 1
        for label, positions in (("entered_top10", gained), ("left_top10", lost)):
            for pos in sorted(positions):
                rows.append((system, selection, depth, qid, label, pool.docs[i, pos], pos + 1,
                             baseline_rank[pos], fusion_rank[pos], before[i], after[i], deltas[i]))
        if not lost and not gained:
            rows.append((system, selection, depth, qid, "changed_within_top10", "", "", "", "",
                         before[i], after[i], deltas[i]))
    return (sum(deltas > 1e-12), sum(deltas < -1e-12), sum(abs(deltas) <= 1e-12))


def best(rows):
    return max(rows, key=lambda r: (r["nDCG@10"], -r["pairs_per_query"]))


def paired_interval(delta, groups):
    rng = np.random.default_rng(650)
    means = []
    for group in groups:
        draws = rng.integers(0, len(group), (10_000, len(group)))
        means.append(delta[group][draws].mean(axis=1))
    low, high = np.quantile(np.mean(means, axis=0), (0.025, 0.975))
    return mean(delta[group].mean() for group in groups), low, high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/repro-v3/runs/dev"))
    parser.add_argument("--data", type=Path, default=Path("data/cqadupstack"))
    parser.add_argument("--variants", type=Path, default=Path("data/query_variants_v3_back.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("runs/repro-v3/p1/cache"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-reference", action="store_true", help="Evaluate the translated cache while the English reference is scoring")
    args = parser.parse_args()
    args.output = args.output or Path("runs/repro-v3/p1/preliminary" if args.skip_reference else "runs/repro-v3/p1/results")
    tasks = ("translated_en",) if args.skip_reference else tuple(TASKS)
    systems = SYSTEMS[:2] if args.skip_reference else SYSTEMS

    queries = [q for q in read_jsonl(args.data / "queries.jsonl") if q["split"] == "dev"]
    qids, forums = [q["query_id"] for q in queries], np.array([q["forum"] for q in queries])
    relevant = defaultdict(set)
    for qid, did, grade in read_qrels(args.data / "qrels.tsv"):
        if grade > 0:
            relevant[qid].add(did)
    if not qids or any(not relevant[qid] for qid in qids):
        raise ValueError("Each dev query must have at least one labeled positive")
    inputs = {name: file_hash(args.data / name) for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
    variant_inputs = {**inputs, "variants": file_hash(args.variants)}

    pools, sources, baselines = {}, {}, {}
    for label in tasks:
        name, field = TASKS[label]
        expected = inputs if field == "en_orig" else variant_inputs
        manifest, rows = saved_run(args.runs, name, expected, set(qids))
        if manifest["config"]["dense_query"] != field or manifest["config"].get("reranker"):
            raise ValueError(f"Unexpected dense baseline: {name}")
        candidates = {row["query_id"]: row["first_stage"][:DEPTH] for row in rows}
        pool = CandidatePool(candidates, qids, relevant, forums)
        dense_order = np.tile(np.arange(DEPTH), (len(qids), 1))
        saved = json.loads((args.runs / name / "metrics.json").read_text(encoding="utf-8"))["macro"]
        if metric_mismatch(pool.macro(pool.measure(dense_order)), saved):
            raise ValueError(f"Dense baseline did not reproduce: {name}")
        pools[label], sources[label], baselines[label] = pool, manifest, dense_order
    del rows
    chinese_pool = pools["translated_en"]
    if not args.skip_reference and sources["translated_en"]["indexes"] != sources["english_reference"]["indexes"]:
        raise ValueError("English reference uses a different dense index")

    zh_scores, zh_meta = {}, {}
    for depth in DEPTHS:
        name = f"dense_mt_natural_rr{depth}"
        manifest, rows = saved_run(args.runs, name, variant_inputs, set(qids))
        config = manifest["config"]["reranker"]
        if config["depth"] != depth or config["query"] != "zh_natural" or manifest["indexes"] != sources["translated_en"]["indexes"]:
            raise ValueError(f"Unexpected Chinese reranker configuration: {name}")
        zh_scores[depth] = matrix_from_rows(rows, chinese_pool)
        zh_meta[depth] = {"run": name, "hash": manifest["outputs"]["scores.jsonl"], "config": config}
        order = np.argsort(-zh_scores[depth], axis=1, kind="stable")
        saved = json.loads((args.runs / name / "metrics.json").read_text(encoding="utf-8"))["macro"]
        if metric_mismatch(chinese_pool.macro(chinese_pool.measure(order)), saved):
            raise ValueError(f"Chinese reranker baseline did not reproduce: {name}")
    del rows
    reranker = zh_meta[DEPTH]["config"]
    if any(any(m["config"][k] != reranker[k] for k in ("model", "revision", "max_length")) for m in zh_meta.values()):
        raise ValueError("Chinese reranker model settings differ by depth")

    en_scores, en_meta = {}, {}
    for label in tasks:
        expected = inputs if label == "english_reference" else variant_inputs
        en_scores[label], en_meta[label] = open_cache(args.cache, label, sources[label], expected, reranker, pools[label])

    args.output.mkdir(parents=True, exist_ok=True)
    records, saved_orders = [], {}
    with gzip.open(args.output / "per_query.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("experiment_id", "query_id", "forum", *METRICS))

        def record(system, method, depth, dw, zw, ew, c, pool, order):
            experiment = {"id": f"p1_{len(records) + 1:04d}", "system": system, "method": method, "depth": depth,
                          "dense_weight": dw, "zh_ce_weight": zw, "en_ce_weight": ew, "c": c,
                          "pairs_per_query": depth * (int(zw > 0) + int(ew > 0))}
            values = pool.measure(order)
            writer.writerows((experiment["id"], qid, forum, *scores) for qid, forum, scores in zip(qids, forums, values))
            records.append({**experiment, **pool.macro(values)})

        for label, pool in pools.items():
            record(label, "dense_only", 0, 1, 0, 0, None, pool, baselines[label])
        for depth in DEPTHS:
            print(f"Evaluating depth {depth}", flush=True)
            zh = zh_scores[depth]
            mt_en = en_scores["translated_en"][:, :depth]
            jobs = [("chinese_ce", chinese_pool, zh), ("translated_en", chinese_pool, mt_en)]
            if not args.skip_reference:
                jobs.append(("english_reference", pools["english_reference"], en_scores["english_reference"][:, :depth]))
            for system, pool, scores in jobs:
                dense, ce = normalize(pool.dense[:, :depth]), normalize(scores)
                ce_order = np.argsort(-scores, axis=1, kind="stable")
                ce_rank = np.argsort(ce_order, axis=1) + 1
                dense_rank = np.arange(1, depth + 1)
                doc_order = np.argsort(pool.docs[:, :depth], axis=1)
                for percent in WEIGHTS:
                    dw = percent / 100
                    zw, ew = (1 - dw, 0) if system == "chinese_ce" else (0, 1 - dw)
                    order = rank_minmax(dense, ce, ce, (dw, zw, ew))
                    if (percent == 0 and not np.array_equal(order, ce_order)) or (percent == 100 and np.any(order != dense_rank - 1)):
                        raise ValueError(f"Min-Max changed an endpoint for {system} at depth {depth}")
                    record(system, "minmax", depth, dw, zw, ew, None, pool, order)
                    if percent in (0, 55) and depth == DEPTH:
                        saved_orders[system, percent] = order
                    for c in CONSTANTS:
                        order = rank_rrf(dense_rank, ce_rank, doc_order, dw, c)
                        record(system, "rrf", depth, dw, zw, ew, c, pool, order)

            dense, zh, en = normalize(chinese_pool.dense[:, :depth]), normalize(zh), normalize(mt_en)
            for dw in WEIGHTS:
                for zw in range(0, 101 - dw, 5):
                    ew = 100 - dw - zw
                    weights = (dw / 100, zw / 100, ew / 100)
                    order = rank_minmax(dense, zh, en, weights)
                    record("bilingual", "minmax", depth, *weights, None, chinese_pool, order)

    changes, change_summary = [], []
    for system in ("chinese_ce", "translated_en"):
        fixed = describe_changes(chinese_pool, saved_orders[system, 0], saved_orders[system, 55], DEPTH,
                                 changes, system, "fixed_p0")
        change_summary.append((system, "fixed_p0", DEPTH, *fixed))
        describe_changes(chinese_pool, baselines["translated_en"], saved_orders[system, 55], DEPTH,
                         changes, system, "fixed_p0_vs_dense")
        chosen = best(r for r in records if r["system"] == system and r["method"] == "minmax")
        depth = chosen["depth"]
        scores = zh_scores[depth] if system == "chinese_ce" else en_scores[system][:, :depth]
        ce = normalize(scores)
        pure = np.argsort(-scores, axis=1, kind="stable")
        blend = rank_minmax(normalize(chinese_pool.dense[:, :depth]), ce, ce,
                            tuple(chosen[key] for key in ("dense_weight", "zh_ce_weight", "en_ce_weight")))
        tuned = describe_changes(chinese_pool, pure, blend, depth, changes, system, "best_minmax")
        change_summary.append((system, "best_minmax", depth, *tuned))
        describe_changes(chinese_pool, baselines["translated_en"][:, :depth], blend, depth,
                         changes, system, "best_minmax_vs_dense")
    with (args.output / "failure_cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("system", "selection", "depth", "query_id", "change", "doc_id", "dense_rank", "baseline_rank", "fusion_rank",
                         "baseline_ndcg", "fusion_ndcg", "delta_ndcg"))
        writer.writerows(changes)
    zh = chinese_pool.measure(saved_orders["chinese_ce", 0])[:, 0]
    en = chinese_pool.measure(saved_orders["translated_en", 0])[:, 0]
    with (args.output / "ce_language_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("query_id", "forum", "chinese_ce_ndcg@10", "translated_en_ce_ndcg@10", "english_minus_chinese",
                         "chinese_first_relevant_rank", "english_first_relevant_rank"))
        for i, (qid, forum) in enumerate(zip(qids, forums)):
            first = []
            for system in ("chinese_ce", "translated_en"):
                positives = np.flatnonzero(chinese_pool.relevant[i, saved_orders[system, 0][i]])
                first.append(int(positives[0]) + 1 if positives.size else "")
            writer.writerow((qid, forum, zh[i], en[i], en[i] - zh[i], *first))

    with (args.output / "experiments.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_json(args.output / "manifest.json", {"split": "dev", "query_count": len(qids), "input_hashes": variant_inputs,
              "dense_source_hashes": {name: m["outputs"]["scores.jsonl"] for name, m in sources.items()},
              "cached_chinese_ce": zh_meta, "cached_english_ce": en_meta, "depths": DEPTHS,
              "dense_weights_percent": list(WEIGHTS), "rrf_constants": CONSTANTS,
              "fixed_reference": {"depth": 100, "method": "minmax", "dense_weight": 0.55},
              "experiment_count": len(records), "per_query_file": "per_query.csv.gz",
              "failure_cases_file": "failure_cases.csv", "ce_language_comparison_file": "ce_language_comparison.csv",
              "bilingual_cases_file": "bilingual_cases.csv"})

    lines = ["# P1 reranking optimization, v3 natural dev", "",
             f"{len(qids)} dev queries, {len(records)} settings. Binary qrels and equal forum weights. "
             "All reranker variants use cached candidates. Score fusion uses per-query, per-depth Min-Max of the "
             "saved CrossEncoder sigmoid scores. The new caches also preserve raw logits.", "",
             "| System | Selection | Method | Depth | Dense / Chinese CE / English CE weights | RRF c | nDCG@10 | MRR@10 | Recall@100 | CE pairs/query |",
             "|---|---|---|---:|---|---:|---:|---:|---:|---:|"]

    def summarize(selection, row):
        weights = "/".join(f"{row[k]:.0%}" for k in ("dense_weight", "zh_ce_weight", "en_ce_weight"))
        lines.append(f"| {row['system']} | {selection} | {row['method']} | {row['depth']} | {weights} | "
                     f"{row['c'] or '—'} | {row['nDCG@10']:.4f} | {row['MRR@10']:.4f} | "
                     f"{row['Recall@100']:.4f} | {row['pairs_per_query']} |")

    for system in systems:
        own = [r for r in records if r["system"] == system]
        summarize("fixed P0 configuration", next(r for r in own if r["method"] == "minmax" and r["depth"] == 100 and r["dense_weight"] == 0.55))
        for method in ("minmax", "rrf"):
            summarize("independently tuned", best(r for r in own if r["method"] == method))
    both = [r for r in records if r["system"] == "bilingual" and r["zh_ce_weight"] > 0 and r["en_ce_weight"] > 0]
    summarize("best two-language CE", best(r for r in both if r["dense_weight"] == 0))
    three_way = best(r for r in both if r["dense_weight"] > 0)
    summarize("best three-way fusion", three_way)
    lines.extend(["", "## Best natural-query configuration by CE budget", "",
                  "| Max CE pairs/query | System | Method | Depth | Dense / Chinese CE / English CE weights | nDCG@10 |",
                  "|---:|---|---|---:|---|---:|"])
    for budget in (10, 20, 40, 50, 100, 200):
        chosen = best(r for r in records if r["system"] != "english_reference" and r["pairs_per_query"] <= budget)
        weights = "/".join(f"{chosen[k]:.0%}" for k in ("dense_weight", "zh_ce_weight", "en_ce_weight"))
        lines.append(f"| {budget} | {chosen['system']} | {chosen['method']} | {chosen['depth']} | {weights} | {chosen['nDCG@10']:.4f} |")
    columns = [f"{system} {method}" for method in ("minmax", "rrf") for system in systems]
    lines.extend(["", "## Best nDCG@10 by depth and fusion method", "",
                  "| Depth | " + " | ".join(columns) + " |", "|---:|" + "---:|" * len(columns)])
    for depth in DEPTHS:
        scores = [best(r for r in records if r["system"] == system and r["method"] == method and r["depth"] == depth)["nDCG@10"]
                  for method in ("minmax", "rrf") for system in systems]
        lines.append(f"| {depth} | " + " | ".join(f"{score:.4f}" for score in scores) + " |")

    lines.extend(["", "## Fusion versus pure reranking at the same depth", "",
                  "Fixed P0 settings use RR100 and 55% dense weight. Best Min-Max settings are selected separately for each reranker on dev.", "",
                  "| System | Setting | Depth | Improved | Degraded | Tied | Queries with a positive from below dense top 10 now in fusion top 10 | Queries with a positive lost from pure CE top 10 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for system, selection, depth, improved, degraded, tied in change_summary:
        promoted = {r[3] for r in changes if r[:2] == (system, selection + "_vs_dense") and r[4] == "entered_top10"}
        lost = {r[3] for r in changes if r[:2] == (system, selection) and r[4] == "left_top10"}
        lines.append(f"| {system} | {selection} | {depth} | {improved} | {degraded} | {tied} | {len(promoted)} | {len(lost)} |")
    lines.extend(["", f"On the shared candidates, pure Chinese CE scores higher than pure translated-English CE on "
                  f"{sum(zh > en + 1e-12)} queries, English scores higher on {sum(en > zh + 1e-12)}, "
                  f"and {sum(abs(zh - en) <= 1e-12)} tie. Only Chinese CE finds a positive in the top 10 for "
                  f"{sum((zh > 0) & (en == 0))} queries, and only English CE does so for {sum((en > 0) & (zh == 0))} queries."])
    depth = three_way["depth"]
    three_order = rank_minmax(normalize(chinese_pool.dense[:, :depth]), normalize(zh_scores[depth]),
                              normalize(en_scores["translated_en"][:, :depth]),
                              tuple(three_way[key] for key in ("dense_weight", "zh_ce_weight", "en_ce_weight")))
    zh_rank = np.argsort(np.argsort(-zh_scores[depth], axis=1, kind="stable"), axis=1) + 1
    en_rank = np.argsort(np.argsort(-en_scores["translated_en"][:, :depth], axis=1, kind="stable"), axis=1) + 1
    three_rank = np.argsort(three_order, axis=1) + 1
    with (args.output / "bilingual_cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("query_id", "forum", "doc_id", "depth", "dense_rank", "chinese_ce_rank", "translated_en_ce_rank",
                         "three_way_rank", "three_way_experiment_id"))
        for i, j in zip(*np.nonzero(chinese_pool.relevant[:, :depth]), strict=True):
            hits = (zh_rank[i, j] <= 10, en_rank[i, j] <= 10, three_rank[i, j] <= 10)
            if any(hits) and not all(hits):
                writer.writerow((qids[i], forums[i], chinese_pool.docs[i, j], depth, j + 1, zh_rank[i, j],
                                 en_rank[i, j], three_rank[i, j], three_way["id"]))
    three_hit = chinese_pool.measure(three_order)[:, 0] > 0
    zh_only, en_only = (zh > 0) & (en == 0), (en > 0) & (zh == 0)
    lines.append(f"The best three-way system preserves a top-10 hit on {sum(three_hit & zh_only)}/{sum(zh_only)} "
                 f"Chinese-only hits and {sum(three_hit & en_only)}/{sum(en_only)} English-only hits.")
    chinese_fixed = chinese_pool.measure(saved_orders["chinese_ce", 55])[:, 0]
    comparisons = (("Translated English CE, fixed P0", saved_orders["translated_en", 55]),
                   ("Best three-way fusion, tuned on dev", three_order))
    lines.extend(["", "| Comparison against fixed P0 Chinese CE | ΔnDCG@10 | 95% paired bootstrap interval |",
                  "|---|---:|---:|"])
    for label, order in comparisons:
        change, low, high = paired_interval(chinese_pool.measure(order)[:, 0] - chinese_fixed, chinese_pool.groups)
        lines.append(f"| {label} | {change:+.4f} | [{low:+.4f}, {high:+.4f}] |")
    lines.extend(["", "Intervals resample queries within each forum. The comparison involving a winner selected on dev is exploratory.", "",
                  "| New score cache | Pairs | Batched inference seconds |", "|---|---:|---:|"])
    for label, manifest in en_meta.items():
        lines.append(f"| {label} | {manifest['pair_count']} | {manifest['inference_seconds']:.1f} |")
    lines.extend(["", "Batched inference times measure this offline scoring run, not online query latency. "
                  "A bilingual system makes two CE evaluations for each candidate it reranks."])
    report = "\n".join(lines) + "\n"
    (args.output / "summary.md").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
