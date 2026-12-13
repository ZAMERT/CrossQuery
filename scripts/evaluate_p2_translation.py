"""Compare P2.2 translations on v3 dev, with the fixed P1 fusion as a follow-up."""

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from cache_p1_reranker import atomic_json, saved_run
from evaluate_p1 import CandidatePool, matrix_from_rows, normalize, open_cache, rank_minmax
from optimize_p0 import DISCOUNTS, ORACLE_DEPTHS, candidate_metrics
from si650_retrieval.data import read_qrels
from si650_retrieval.evaluation import evaluate
from si650_retrieval.io import file_hash, read_jsonl, unique, write_jsonl
from si650_retrieval.pipeline import execute


FIELDS = ("mt_plain_natural", "mt_technical_natural", "mt_retrieval_natural")
P1_DEPTH = 50
P1_WEIGHTS = (0.40, 0.45, 0.15)
DENSE_METRICS = ("nDCG@10", "MRR@10", "Recall@20", "Recall@50", "Recall@100",
                 *(f"Oracle nDCG@10 d{d}" for d in ORACLE_DEPTHS))


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table_file(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_dense(args, field, inputs, qids):
    base = args.runs / "dense_mt_natural"
    if field == FIELDS[0]:
        path = base
    else:
        parent = args.workspace / "configs"
        path = (args.workspace / "runs" / field).resolve()
        config_path = parent / f"{field}.json"
        config = dict(json_file(base / "manifest.json")["config"])
        config.update(run_id=f"p2_dev_{field}", output=str(path), dense_query=field, data=str(args.data.resolve()),
                      variants=str(args.variants.resolve()), dense_index=str(args.index.resolve()))
        if config_path.exists() and json_file(config_path) != config:
            raise ValueError(f"Dense config has changed: {config_path}")
        atomic_json(config_path, config)
        if not (path / "manifest.json").is_file():
            print(f"Retrieving {field}", flush=True)
            execute(config_path)
        elif json_file(path / "manifest.json")["config"] != config:
            raise ValueError(f"Saved dense run does not match the config: {path}")
    manifest, rows = saved_run(path.parent, path.name, inputs, qids)
    return manifest, {r["query_id"]: r["first_stage"] for r in rows}


def score_missing(args, pairs, reranker, identity):
    if not pairs:
        return {}
    import torch
    from sentence_transformers import CrossEncoder

    path = args.workspace / "rerank_cache"
    config = path / "config.json"
    settings = {**identity, "reranker": reranker, "batch_size": 16, "activation": "Sigmoid", "block_size": 512}
    if config.exists() and json_file(config) != settings:
        raise ValueError(f"The existing rerank cache is for a different experiment: {config}")
    atomic_json(config, settings)
    docs_needed = {did for _, _, did, _ in pairs}
    docs = {}
    with (args.data / "corpus.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["doc_id"] in docs_needed:
                docs[row["doc_id"]] = row["contents"]
    if set(docs) != docs_needed:
        raise ValueError("Some candidates are absent from the corpus")
    pairs.sort(key=lambda item: len(item[3]) + len(docs[item[2]]))
    scores, model, elapsed = {}, None, 0.0
    for start in range(0, len(pairs), settings["block_size"]):
        block = pairs[start:start + settings["block_size"]]
        dest = path / "blocks" / f"{start:06}.json"
        keys = [(lang, qid, did) for lang, qid, did, _ in block]
        if dest.is_file():
            cached = json_file(dest)
            if [tuple(row[:3]) for row in cached["rows"]] != keys:
                raise ValueError(f"The stored scoring order changed: {dest}")
        else:
            if model is None:
                torch.cuda.empty_cache()
                model = CrossEncoder(reranker["model"], revision=reranker["revision"], device="cuda",
                                     max_length=reranker["max_length"], trust_remote_code=False)
                if type(model.activation_fn).__name__ != "Sigmoid":
                    raise ValueError("Reranker activation differs from P1")
            before = time.perf_counter()
            with torch.inference_mode():
                raw = model.predict([(query, docs[did]) for _, _, did, query in block], batch_size=settings["batch_size"],
                                    convert_to_tensor=True, activation_fn=torch.nn.Identity(), show_progress_bar=False).reshape(-1)
                values = model.activation_fn(raw)
                if len(raw) != len(block) or not torch.isfinite(raw).all() or not torch.isfinite(values).all():
                    raise ValueError("Invalid reranker output")
                logits, values = raw.cpu().tolist(), values.cpu().tolist()
            cached = {"seconds": time.perf_counter() - before,
                      "rows": [[*key, logit, score] for key, logit, score in zip(keys, logits, values, strict=True)]}
            atomic_json(dest, cached)
        elapsed += cached["seconds"]
        scores.update({(lang, qid, did): (logit, score) for lang, qid, did, logit, score in cached["rows"]})
        print(f"Fixed P1 reranking: {len(scores)}/{len(pairs)} new pairs, {elapsed:.1f}s inference", flush=True)
    atomic_json(path / "manifest.json", {"config": settings, "new_pairs": len(scores), "inference_seconds": elapsed})
    return scores


def fixed_p1(args, winner, ranked, manifests, inputs, variants, pools, qids):
    baseline = pools[FIELDS[0]]
    zh_runs, zh_info = {}, {}
    reranker = None
    for depth in (100, 50):
        meta, rows = saved_run(args.runs, f"dense_mt_natural_rr{depth}", inputs, set(qids))
        settings = meta["config"]["reranker"]
        if settings["depth"] != depth or settings["query"] != "zh_natural" or meta["indexes"] != manifests[FIELDS[0]]["indexes"]:
            raise ValueError(f"Unexpected Chinese CE source at depth {depth}")
        if reranker is not None and any(settings[k] != reranker[k] for k in ("model", "revision", "max_length")):
            raise ValueError("Chinese CE caches use different model settings")
        reranker = settings
        zh_runs[depth] = {r["query_id"]: r["rerank_scores"] for r in rows}
        zh_info[depth] = meta["outputs"]["scores.jsonl"]
        if depth == P1_DEPTH:
            zh_baseline = matrix_from_rows(rows, baseline)
        del rows

    en_baseline, en_info = open_cache(args.p1_cache, "translated_en", manifests[FIELDS[0]], inputs, reranker, baseline)
    en_rows = unique(read_jsonl(args.p1_cache / "translated_en/scores.jsonl"), "query_id")
    pool = pools[winner]
    known, missing = {}, []
    for qid in qids:
        row = variants[qid]
        for did, _ in ranked[winner][qid][:P1_DEPTH]:
            for lang, text in (("zh", row["zh_natural"]), ("en", row[winner])):
                key = (lang, qid, did)
                if lang == "zh" and did in zh_runs[50][qid]:
                    known[key] = (None, zh_runs[50][qid][did], "p1_chinese_rr50")
                elif lang == "zh" and did in zh_runs[100][qid]:
                    known[key] = (None, zh_runs[100][qid][did], "p1_chinese_rr100")
                elif lang == "en" and text == row[FIELDS[0]] and did in en_rows[qid]["rerank_scores"]:
                    known[key] = (en_rows[qid]["rerank_logits"][did], en_rows[qid]["rerank_scores"][did], "p1_identical_en")
                else:
                    missing.append((*key, text))
    identity = {"winner": winner, "winner_scores_sha256": manifests[winner]["outputs"]["scores.jsonl"],
                "translation_input_sha256": file_hash(args.variants), "weights": P1_WEIGHTS, "depth": P1_DEPTH,
                "chinese_sources": {str(k): v for k, v in zh_info.items()}, "english_source": en_info["scores_sha256"]}
    cache_count = Counter((key[0], row[2]) for key, row in known.items())
    missing_count = Counter(item[0] for item in missing)
    print(f"Fixed P1: {sum(cache_count.values())} reused pairs, {len(missing)} new pairs ({dict(missing_count)})", flush=True)
    fresh = score_missing(args, missing, reranker, identity)
    known.update({key: (*pair, "new") for key, pair in fresh.items()})
    assert len(known) == len(qids) * P1_DEPTH * 2
    write_jsonl(args.workspace / "rerank_scores.jsonl", ({"query_id": qid, "doc_id": did, "language": lang,
                 "logit": logit, "score": score, "source": source} for (lang, qid, did), (logit, score, source) in known.items()))
    zh, en = (np.asarray([[known[lang, qid, did][1] for did in docs[:P1_DEPTH]] for qid, docs in zip(qids, pool.docs)])
              for lang in ("zh", "en"))
    outputs, per_query = {}, []
    for field, candidate_pool, chinese, english in ((FIELDS[0], baseline, zh_baseline, en_baseline[:, :P1_DEPTH]),
                                                     (winner, pool, zh, en)):
        order = rank_minmax(normalize(candidate_pool.dense[:, :P1_DEPTH]), normalize(chinese), normalize(english), P1_WEIGHTS)
        stats = candidate_pool.measure(order)
        outputs[field] = candidate_pool.macro(stats)
        for qid, row, doc_ids in zip(qids, stats, np.take_along_axis(candidate_pool.docs, order, axis=1)):
            per_query.append({"strategy": field, "query_id": qid, **dict(zip(("nDCG@10", "MRR@10", "Recall@100"), row)),
                              "top10_ids": " ".join(doc_ids[:10])})
    table_file(args.workspace / "fixed_p1_per_query.csv", per_query)
    atomic_json(args.workspace / "fixed_p1.json", {"comparison": outputs, "config": identity,
                "pairs_per_query": P1_DEPTH * 2, "reused": {f"{lang}:{source}": n for (lang, source), n in cache_count.items()},
                "new": dict(missing_count)})
    return outputs, cache_count, missing_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/repro-v3/runs/dev"))
    parser.add_argument("--data", type=Path, default=Path("data/cqadupstack"))
    parser.add_argument("--index", type=Path, default=Path("indexes/cqadupstack_dense"))
    parser.add_argument("--workspace", type=Path, default=Path("runs/repro-v3/p2"))
    parser.add_argument("--variants", type=Path, default=Path("runs/repro-v3/p2/translation/variants.jsonl"))
    parser.add_argument("--p1-cache", type=Path, default=Path("runs/repro-v3/p1/cache"))
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    variants = unique(read_jsonl(args.variants), "query_id")
    queries = [row for row in read_jsonl(args.data / "queries.jsonl") if row["split"] == "dev"]
    qids = [row["query_id"] for row in queries]
    if len(qids) != 528 or set(qids) != set(variants) or any(not row[f].strip() for row in variants.values() for f in FIELDS):
        raise ValueError("Expected all three strategies for the same 528 dev queries")
    verification = json_file(args.workspace / "translation/baseline_verification.json")
    inputs = {key: file_hash(args.data / key) for key in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
    plain_inputs = {**inputs, "variants": verification["plain_sha256"]}
    new_inputs = {**inputs, "variants": file_hash(args.variants)}
    qrels = [item for item in read_qrels(args.data / "qrels.tsv") if item[0] in variants]
    relevant, groups = defaultdict(set), defaultdict(list)
    for qid, did, grade in qrels:
        if grade > 0:
            relevant[qid].add(did)
    for row in queries:
        groups[row["forum"]].append(row["query_id"])

    reports, ranked, manifests, per_query = {}, {}, {}, []
    for field in FIELDS:
        manifests[field], ranked[field] = run_dense(args, field, plain_inputs if field == FIELDS[0] else new_inputs, set(qids))
        if manifests[field]["indexes"] != manifests[FIELDS[0]]["indexes"]:
            raise ValueError(f"Dense index differs: {field}")
        coarse, rows = evaluate(queries, qrels, ranked[field])
        reports[field] = {**coarse["macro"], **candidate_metrics(ranked[field], groups, relevant)}
        for row in rows:
            qid = row["query_id"]
            metrics = candidate_metrics({qid: ranked[field][qid]}, {row["forum"]: [qid]}, relevant)
            per_query.append({"strategy": field, **row, **metrics})
    table_file(args.workspace / "dense_per_query.csv", per_query)
    winner = max(FIELDS[1:], key=lambda f: reports[f]["nDCG@10"])
    baseline_q = {row["query_id"]: row["nDCG@10"] for row in per_query if row["strategy"] == FIELDS[0]}
    audit = []
    for row in per_query:
        field, qid = row["strategy"], row["query_id"]
        if field != FIELDS[0]:
            audit.append({"strategy": field, "query_id": qid, "zh_natural": variants[qid]["zh_natural"],
                          "plain": variants[qid][FIELDS[0]], "treatment": variants[qid][field],
                          "plain_ndcg": baseline_q[qid], "treatment_ndcg": row["nDCG@10"],
                          "delta_ndcg": row["nDCG@10"] - baseline_q[qid]})
    write_jsonl(args.workspace / "translation_audit.jsonl", sorted(audit, key=lambda r: (r["strategy"], -abs(r["delta_ndcg"]))))
    headers = " | ".join(DENSE_METRICS)
    lines = ["# P2.2 prompt-only translation experiment", "",
             f"{len(queries)} natural v3 dev queries. All systems use the same dense index and equal forum weights.", "",
             f"| Strategy | {headers} |", "|---|" + "---:|" * len(DENSE_METRICS)]
    for field, summary in reports.items():
        lines.append(f"| {field} | " + " | ".join(f"{summary[key]:.4f}" for key in DENSE_METRICS) + " |")
    lines.extend(["", f"Best new strategy by dense nDCG@10: **{winner}**."])
    (args.workspace / "dense_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    if args.retrieval_only:
        return

    forums = np.array([row["forum"] for row in queries])
    pools = {f: CandidatePool({qid: ranked[f][qid][:100] for qid in qids}, qids, relevant, forums) for f in (FIELDS[0], winner)}
    comparison, cached, missing = fixed_p1(args, winner, ranked, manifests, plain_inputs, variants, pools, qids)
    lines.extend(["", "## Fixed P1 rerank and fusion", "", "Top 50, Dense / Chinese CE / translated English CE = 40% / 45% / 15%.", "",
                  "| Strategy | nDCG@10 | MRR@10 | Recall@100 |", "|---|---:|---:|---:|"])
    for field, scores in comparison.items():
        lines.append(f"| {field} | {scores['nDCG@10']:.4f} | {scores['MRR@10']:.4f} | {scores['Recall@100']:.4f} |")
    lines.extend(["", f"Reused **{sum(cached.values()):,}** prior CE scores. New scores: {missing['zh']:,} Chinese, "
                  f"{missing['en']:,} translated English. No P1 tuning grid was repeated."])
    (args.workspace / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
