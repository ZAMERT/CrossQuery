"""Checkpointed CrossEncoder inference shared by experiment runners."""

import json
import time

from .io import file_hash, write_json, write_jsonl


DEPTH = 100


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def score_task(args, model, label, source, field, queries, docs, candidates, inputs, reranker, *, depth=DEPTH):
    import torch

    task_dir = args.output / label
    task_dir.mkdir(parents=True, exist_ok=True)
    settings = {"task": label, "source_run": source["config"]["run_id"],
                "source_scores_sha256": source["outputs"]["scores.jsonl"], "input_hashes": inputs,
                "query_field": field, "model": reranker["model"], "revision": reranker["revision"],
                "max_length": reranker["max_length"], "depth": depth, "device": args.device,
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
