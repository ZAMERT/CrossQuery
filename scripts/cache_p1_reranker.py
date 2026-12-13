"""Score saved natural v3 dev candidates with the two English query variants."""

import argparse
import json
import time
from pathlib import Path

from si650_retrieval.io import file_hash, read_jsonl, write_json, write_jsonl


DEPTH = 100
TASKS = {"translated_en": ("dense_mt_natural", "mt_plain_natural"),
         "english_reference": ("dense_en", "en_orig")}


def saved_run(runs, name, inputs, qids):
    path = runs / name
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["config"]["split"] != "dev" or any(manifest["input_hashes"].get(k) != v for k, v in inputs.items()):
        raise ValueError(f"Run does not match the dev inputs: {path}")
    scores = path / "scores.jsonl"
    if file_hash(scores) != manifest["outputs"]["scores.jsonl"]:
        raise ValueError(f"Saved rankings have changed: {scores}")
    rows = read_jsonl(scores)
    if len(rows) != len(qids) or {r["query_id"] for r in rows} != qids:
        raise ValueError(f"Unexpected query IDs in {path}")
    return manifest, rows


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def score_task(args, model, label, source, field, queries, docs, candidates, inputs, reranker):
    import torch

    task_dir = args.output / label
    task_dir.mkdir(parents=True, exist_ok=True)
    settings = {"task": label, "source_run": source["config"]["run_id"],
                "source_scores_sha256": source["outputs"]["scores.jsonl"], "input_hashes": inputs,
                "query_field": field, "model": reranker["model"], "revision": reranker["revision"],
                "max_length": reranker["max_length"], "depth": DEPTH, "device": args.device,
                "activation": type(model.activation_fn).__name__, "batch_size": args.batch_size,
                "block_size": args.block_size, "dtype": str(next(model.parameters()).dtype)}
    config_path = task_dir / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"Cache settings differ: {config_path}")
    else:
        atomic_json(config_path, settings)

    output = task_dir / "scores.jsonl"
    complete = task_dir / "manifest.json"
    if complete.exists():
        if json.loads(complete.read_text(encoding="utf-8"))["scores_sha256"] != file_hash(output):
            raise ValueError(f"Completed scores have changed: {output}")
        print(f"{label}: using completed cache", flush=True)
        return

    pairs = [(qid, did) for qid, hits in candidates.items() for did, _ in hits]
    # Sort across queries to keep similarly sized inputs together and reduce padding.
    pairs.sort(key=lambda pair: len(queries[pair[0]][field]) + len(docs[pair[1]]))
    gathered, elapsed = {}, 0.0
    for i in range(0, len(pairs), args.block_size):
        block_pairs = pairs[i:i + args.block_size]
        path = task_dir / "blocks" / f"{i // args.block_size:04}.json"
        if path.is_file():
            block = json.loads(path.read_text(encoding="utf-8"))
            if [tuple(record[:2]) for record in block["pairs"]] != block_pairs:
                raise ValueError(f"Cached query-document pairs have changed: {path}")
        else:
            model_inputs = [(queries[qid][field], docs[did]) for qid, did in block_pairs]
            start = time.perf_counter()
            with torch.inference_mode():
                logits = model.predict(model_inputs, batch_size=args.batch_size, convert_to_tensor=True,
                                       activation_fn=torch.nn.Identity(), show_progress_bar=False).reshape(-1)
                scores = model.activation_fn(logits)
                if len(logits) != len(block_pairs) or not torch.isfinite(logits).all() or not torch.isfinite(scores).all():
                    raise ValueError(f"Invalid reranker scores in {label} block {i}")
                logits, scores = logits.cpu().tolist(), scores.cpu().tolist()
            block = {"seconds": time.perf_counter() - start,
                     "pairs": [[qid, did, logit, score] for (qid, did), logit, score in zip(block_pairs, logits, scores)]}
            atomic_json(path, block)
        elapsed += block["seconds"]
        gathered.update({(q, d): (logit, score) for q, d, logit, score in block["pairs"]})
        print(f"{label}: {len(gathered)}/{len(pairs)} pairs, {elapsed:.1f}s inference", flush=True)

    records = []
    for qid, hits in candidates.items():
        records.append({"query_id": qid, "first_stage": hits,
                        "rerank_logits": {did: gathered[qid, did][0] for did, _ in hits},
                        "rerank_scores": {did: gathered[qid, did][1] for did, _ in hits}})
    temporary = output.with_suffix(".tmp")
    write_jsonl(temporary, records)
    temporary.replace(output)
    atomic_json(complete, {"config": settings, "query_count": len(candidates), "pair_count": len(pairs),
                           "inference_seconds": elapsed, "scores_sha256": file_hash(output)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/repro-v3/runs/dev"))
    parser.add_argument("--data", type=Path, default=Path("data/cqadupstack"))
    parser.add_argument("--variants", type=Path, default=Path("data/query_variants_v3_back.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/repro-v3/p1/cache"))
    parser.add_argument("--task", action="append", choices=tuple(TASKS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=1024)
    args = parser.parse_args()
    if args.batch_size < 1 or args.block_size < 1:
        parser.error("batch and block sizes must be positive")

    inputs = {name: file_hash(args.data / name) for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
    variants = {r["query_id"]: r for r in read_jsonl(args.variants)}
    queries = {q["query_id"]: q for q in read_jsonl(args.data / "queries.jsonl") if q["split"] == "dev"}
    if set(queries) != set(variants):
        raise ValueError("Expected one v3 variant row per dev query")
    for qid, query in queries.items():
        query["mt_plain_natural"] = variants[qid]["mt_plain_natural"]
    variant_inputs = {**inputs, "variants": file_hash(args.variants)}
    chinese, rows = saved_run(args.runs, "dense_mt_natural_rr100", variant_inputs, set(queries))
    reranker = chinese["config"]["reranker"]
    if reranker["depth"] != DEPTH or reranker["query"] != "zh_natural":
        raise ValueError("Expected the existing Chinese RR100 result")
    chinese_candidates = {r["query_id"]: [d for d, _ in r["first_stage"][:DEPTH]] for r in rows}
    del rows

    tasks, doc_ids = {}, set()
    for label in args.task or TASKS:
        run, field = TASKS[label]
        expected = inputs if field == "en_orig" else variant_inputs
        source, rows = saved_run(args.runs, run, expected, set(queries))
        if source["indexes"] != chinese["indexes"] or source["config"].get("dense_query") != field:
            raise ValueError(f"Unexpected candidate source: {run}")
        candidates = {r["query_id"]: r["first_stage"][:DEPTH] for r in rows}
        if any(len(hits) != DEPTH or len({d for d, _ in hits}) != DEPTH for hits in candidates.values()):
            raise ValueError(f"Candidate source must provide {DEPTH} unique hits per query: {run}")
        if label == "translated_en" and any([d for d, _ in hits] != chinese_candidates[qid]
                                            for qid, hits in candidates.items()):
            raise ValueError("Translated candidates do not match the existing Chinese reranker")
        tasks[label] = (source, field, candidates, expected)
        doc_ids.update(d for hits in candidates.values() for d, _ in hits)
    del rows

    docs = {}
    with (args.data / "corpus.jsonl").open(encoding="utf-8") as stream:
        for doc in map(json.loads, stream):
            if doc["doc_id"] in doc_ids:
                docs[doc["doc_id"]] = doc["contents"]
    if set(docs) != doc_ids:
        raise ValueError("The corpus does not contain all saved candidates")

    from sentence_transformers import CrossEncoder

    model = CrossEncoder(reranker["model"], revision=reranker["revision"], device=args.device,
                         max_length=reranker["max_length"], trust_remote_code=False)
    for label, (source, field, candidates, expected) in tasks.items():
        score_task(args, model, label, source, field, queries, docs, candidates, expected, reranker)


if __name__ == "__main__":
    main()
