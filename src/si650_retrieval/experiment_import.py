"""Validate lightweight results received from another checkout."""

from collections import defaultdict
from math import isclose
from pathlib import Path
from shutil import copyfile
from statistics import mean
from tempfile import TemporaryDirectory

from .experiment_catalog import METRICS, read_json, same_index
from .experiment_runs import ExperimentRuns
from .io import file_hash, read_jsonl, unique, write_json


RESULT_FILES = ("metrics.json", "per_query.jsonl", "manifest.json")


def run_name(catalog, folder, variant):
    if folder.name in catalog.systems:
        return folder.name
    if variant in ("full", "mixed"):
        return next((name for name, spec in catalog.systems.items() if spec.get("suite_legacy") == folder.name), None)
    return None


def check_system(engine, variant, name, manifest, folder):
    catalog = engine.catalog
    spec = catalog.systems[name]
    settings = catalog.settings
    fields = settings["variants"][variant]
    method = spec["method"]
    config = manifest.get("config", {})
    if method in ("dense", "bm25"):
        field = "dense_query" if method == "dense" else "lexical_query"
        expected = {"method": method, field: fields[spec["query"]], "top_k": settings["retrieval"]["top_k"],
                    "seed": settings["retrieval"]["seed"]}
        if method == "dense":
            expected["query_max_length"] = settings["retrieval"]["query_max_length"]
        valid = all(config.get(key) == value for key, value in expected.items())
    elif "experiment" in manifest:
        valid = manifest["experiment"] == spec
    elif method == "rrf":
        valid = (manifest.get("method"), manifest.get("bm25_weight"), manifest.get("c")) == (
            "rrf", spec["bm25_weight"], spec["c"])
    else:
        preset = manifest.get("preset", {})
        weights = {key: value for key, value in spec["weights"].items() if value}
        saved = {key: value for key, value in preset.get("weights", {}).items() if value}
        queries = {key: fields[key] for key in weights if key != "dense"}
        valid = (preset.get("depth") == spec["depth"] and
                 saved == weights and manifest.get("queries") == queries)
    if method == "rerank":
        params = settings["reranker"]
        score_settings = {**params, "batch_size": spec.get("batch_size", params["batch_size"])}
        valid = valid and all(manifest.get("reranker", {}).get(key) == value for key, value in score_settings.items())
    if not valid:
        raise ValueError(f"System settings do not match {variant}/{name}: {folder}")


def check_indexes(engine, variant, name, manifest, folder):
    spec = engine.catalog.systems[name]
    method = spec["method"]
    required = ("lexical", "dense") if method == "rrf" else ("lexical",) if method == "bm25" else ("dense",)
    indexes = dict(manifest.get("indexes", {}))
    if any(key not in indexes for key in required) and variant in ("full", "mixed"):
        dependencies = {"lexical": "bm25_mt", "dense": "dense_zh" if method == "rrf" else "dense_mt"}
        hashes = dict(zip(required, manifest.get("scores_sha256", ())))
        if method == "rerank":
            hashes["dense"] = manifest.get("source_scores_sha256")
        for key in required:
            path = folder.parent / dependencies[key] / "manifest.json"
            if key not in indexes and path.is_file():
                source = read_json(path)
                name = run_name(engine.catalog, path.parent, variant)
                check_system(engine, variant, name, source, path.parent)
                digest = source.get("outputs", {}).get("scores.jsonl")
                if source.get("input_hashes") == engine.input_hashes(variant) and digest and hashes.get(key) == digest:
                    indexes.update(source.get("indexes", {}))
    max_length = engine.catalog.settings["indexes"][engine.catalog.index]["max_length"]
    for key in required:
        index = indexes.get(key, {})
        expected_backend = "dense" if key == "dense" else "pyserini"
        if (index.get("backend") != expected_backend or index.get("corpus_sha256") != engine.inputs["corpus.jsonl"]
                or (key == "dense" and index.get("max_length") != max_length)
                or (key in engine.indexes and not same_index(engine.indexes[key], index))):
            raise ValueError(f"Missing or incompatible {key} index for {folder}; check --index and include the retrieval manifests")
    return {key: indexes[key] for key in required}


def check_metrics(engine, folder, manifest):
    if any(not (folder / name).is_file() for name in RESULT_FILES):
        raise ValueError(f"Expected metrics.json, per_query.jsonl and manifest.json: {folder}")
    for name in ("metrics.json", "per_query.jsonl"):
        expected = manifest.get("outputs", {}).get(name)
        if expected and file_hash(folder / name) != expected:
            raise ValueError(f"File differs from the result manifest: {folder / name}")
    metrics = read_json(folder / "metrics.json")
    queries = unique(read_jsonl(folder / "per_query.jsonl"), "query_id")
    if queries.keys() != engine.queries.keys() or metrics.get("query_count") != len(queries):
        raise ValueError(f"Incomplete {engine.split} query coverage: {folder}")
    by_forum = defaultdict(list)
    for qid, row in queries.items():
        forum = engine.queries[qid]["forum"]
        if row.get("forum") != forum or any(not 0 <= row[key] <= 1 for key in METRICS):
            raise ValueError(f"Invalid per-query metrics for {qid}: {folder}")
        by_forum[forum].append(row)
    expected = {forum: {key: mean(row[key] for row in rows) for key in METRICS}
                for forum, rows in by_forum.items()}
    per_forum = metrics["per_forum"]
    if per_forum.keys() != expected.keys() or any(
            not isclose(per_forum[forum][key], value, abs_tol=1e-10)
            for forum, row in expected.items() for key, value in row.items()):
        raise ValueError(f"Forum metrics do not match per-query results: {folder}")
    if any(not isclose(metrics["macro"][key], mean(row[key] for row in expected.values()), abs_tol=1e-10)
           for key in METRICS):
        raise ValueError(f"Macro metrics do not match per-forum results: {folder}")


def import_results(catalog, source, splits, jobs):
    if not source.is_dir():
        raise ValueError(f"Extract the result files into a directory: {source}")
    selected = set(jobs)
    engines, pending = {}, {}
    for metrics_file in sorted(source.rglob("metrics.json")):
        folder = metrics_file.parent
        manifest = read_json(folder / "manifest.json")
        split = manifest.get("config", manifest).get("split")
        variant = manifest.get("variant", folder.parent.name)
        name = run_name(catalog, folder, variant)
        if split not in splits or (variant, name) not in selected:
            continue
        if split not in engines:
            engines[split] = ExperimentRuns(catalog, split, allow_test=True)
        engine = engines[split]
        if manifest.get("input_hashes") != engine.input_hashes(variant):
            raise ValueError(f"Data, qrels or translations differ: {folder}")
        check_system(engine, variant, name, manifest, folder)
        indexes = check_indexes(engine, variant, name, manifest, folder)
        check_metrics(engine, folder, manifest)
        key = split, variant, name
        previous = pending.get(key)
        state, local = catalog.result(*key)
        if previous or state in ("complete", "saved", "imported"):
            other = previous[0] if previous else local
            if read_json(folder / "metrics.json")["macro"] != read_json(other / "metrics.json")["macro"] or (
                    file_hash(folder / "per_query.jsonl") != file_hash(other / "per_query.jsonl")):
                raise ValueError(f"Different results already exist for {'/'.join(key)}; use --tag to keep both")
            print(f"{'/'.join(key)}: already present")
            continue
        pending[key] = folder, indexes
    if not engines:
        raise ValueError("No matching result directories found. Preserve the variant and system folder names.")
    for key, (folder, indexes) in pending.items():
        output = catalog.imported_directory(*key)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".import-", dir=output.parent) as staging:
            temp = Path(staging) / "result"
            temp.mkdir()
            for name in RESULT_FILES:
                copyfile(folder / name, temp / name)
            write_json(temp / "import.json", {"index": catalog.index, "indexes": indexes,
                       "split": key[0], "variant": key[1], "system": key[2]})
            temp.rename(output)
        print(f"{'/'.join(key)}: imported")
    return len(pending)
