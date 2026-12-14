"""Run registered retrieval, fusion, and reranking experiments."""

import json
import os
import sys
from itertools import groupby
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

from .data import read_qrels
from .evaluation import evaluate
from .experiment_catalog import read_json, same_index
from .io import file_hash, read_jsonl, unique, write_jsonl
from .pipeline import execute
from .reranking import CrossEncoderReranker, RerankPlan, resolve_dense_query
from .retrieval import rrf
from .score_cache import atomic_json, score_task


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


class ExperimentRuns:
    def __init__(self, catalog, split, allow_test):
        if split == "test" and not allow_test:
            raise ValueError("Test evaluation requires --allow-test after freezing settings")
        self.catalog = catalog
        self.split = split
        self.allow_test = allow_test
        settings = catalog.settings
        self.data = catalog.root / settings["data"]
        self.variants_file = catalog.root / settings["splits"][split]["variants"]
        self.lexical_index = catalog.root / settings["lexical_index"]
        self.dense_index = catalog.dense_index()
        self.indexes = {key: read_json(path / "manifest.json") for key, path in
                        (("lexical", self.lexical_index), ("dense", self.dense_index))
                        if path is not None and (path / "manifest.json").is_file()}
        self.inputs = {name: file_hash(self.data / name) for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
        self.queries = unique((q for q in rows(self.data / "queries.jsonl") if q["split"] == split), "query_id")
        if len(self.queries) != settings["splits"][split]["queries"]:
            raise ValueError(f"Wrong number of {split} queries")
        self.qrels = [row for row in read_qrels(self.data / "qrels.tsv") if row[0] in self.queries]
        self.translations = None

    def input_hashes(self, variant):
        if variant == "english":
            return self.inputs
        if self.translations is None:
            self.translations = {**self.inputs, "variants": file_hash(self.variants_file)}
        return self.translations

    def lookup(self, variant, name):
        state, path = self.catalog.result(self.split, variant, name)
        if state == "incomplete":
            raise ValueError(f"Incomplete output at {path}. Preserve it and use --tag to start a fresh run.")
        if state in ("pending", "resumable"):
            return None
        manifest = read_json(path / "manifest.json")
        if manifest.get("input_hashes") != self.input_hashes(variant):
            raise ValueError(f"Inputs have changed for saved run {path}. Use a new --tag.")
        if read_json(path / "metrics.json").get("query_count") != len(self.queries):
            raise ValueError(f"Incomplete query coverage in {path}")
        provenance = read_json(path / "import.json") if state == "imported" else manifest
        for key, index in provenance.get("indexes", {}).items():
            if key in self.indexes and not same_index(self.indexes[key], index):
                raise ValueError(f"Index has changed for saved run {path}. Use a new --tag or restore the original index.")
        if state == "complete" and "experiment" in manifest:
            if manifest["experiment"] != self.catalog.systems[name]:
                raise ValueError(f"Configuration changed for {path}. Use a new --tag.")
            stored = manifest.get("reranker")
            if stored:
                current = self.catalog.settings["reranker"]
                batch = self.catalog.systems[name].get("batch_size", current["batch_size"])
                if stored != {**current, "batch_size": batch} or manifest.get("device") != self.catalog.device:
                    raise ValueError(f"Reranker settings changed for {path}. Use a new --tag.")
        if state == "complete" and self.catalog.systems[name]["method"] in ("bm25", "dense"):
            current = self.retrieval_config(variant, name, path)
            saved = manifest.get("config", {})
            reusable = (path / "scores.jsonl").is_file()
            fields = ("method", "split", "seed", "top_k", "dense_query", "lexical_query", "query_max_length")
            matches = saved == current if reusable else all(saved.get(k) == current.get(k) for k in fields)
            if not matches:
                raise ValueError(f"Configuration changed for {path}. Use a new --tag.")
        return path, manifest

    def retrieval_config(self, variant, name, output):
        cfg = self.catalog.settings
        spec = self.catalog.systems[name]
        fields = cfg["variants"][variant]
        config = {"run_id": f"{cfg['name']}-{self.catalog.output.name}-{self.split}-{variant}-{name}",
                  "split": self.split,
                  "data": str(self.data), "output": str(output), "method": spec["method"],
                  "top_k": cfg["retrieval"]["top_k"], "seed": cfg["retrieval"]["seed"]}
        if variant != "english":
            config["variants"] = str(self.variants_file)
        if spec["method"] == "bm25":
            config.update(lexical_index=str(self.lexical_index), lexical_query=fields[spec["query"]])
        else:
            if self.dense_index is None:
                raise ValueError(f"No local index matches {self.catalog.index}; run experiment plan to see index paths")
            config.update(dense_index=str(self.dense_index), dense_query=fields[spec["query"]],
                          query_max_length=cfg["retrieval"]["query_max_length"], device=self.catalog.device)
        return config

    def retrieve(self, variant, name, *, require_scores=False):
        existing = self.lookup(variant, name)
        if existing and (not require_scores or not (existing[0] / "import.json").is_file()):
            return existing
        output = self.catalog.directory(self.split, variant, name)
        config = self.retrieval_config(variant, name, output)
        config_path = output.parent / "configs" / f"{name}.json"
        atomic_json(config_path, config)
        print(f"{self.split}/{variant}/{name}: retrieving", flush=True)
        execute(config_path, allow_test=self.allow_test)
        self.catalog.write_report()
        return self.lookup(variant, name)

    def source(self, variant, name):
        existing = self.lookup(variant, name)
        if existing and (existing[0] / "scores.jsonl").is_file():
            path, manifest = existing
        elif name == "dense-translated" and (quality := self.lookup(variant, "crossquery-quality")) and (
                quality[0] / "scores.jsonl").is_file():
            path, manifest = quality
            config = manifest["config"]
            if resolve_dense_query(config) != self.catalog.settings["variants"][variant]["en"]:
                raise ValueError(f"Wrong first-stage query in {path}")
        elif existing and (existing[0] / "import.json").is_file():
            path, manifest = self.retrieve(variant, name, require_scores=True)
        elif existing:
            raise ValueError(f"No candidate scores in {existing[0]}; use a new --tag to rebuild candidates")
        else:
            path, manifest = self.retrieve(variant, name)
        scores = path / "scores.jsonl"
        if file_hash(scores) != manifest["outputs"]["scores.jsonl"]:
            raise ValueError(f"Candidate scores have changed: {scores}")
        return scores, manifest

    def save(self, variant, name, rankings, provenance):
        if rankings.keys() != self.queries.keys():
            raise ValueError(f"{variant}/{name} does not have a result for each query")
        output = self.catalog.directory(self.split, variant, name)
        metrics, per_query = evaluate(list(self.queries.values()), self.qrels, rankings)
        write_jsonl(output / "rankings.jsonl", ({"query_id": qid, "ranking": hits} for qid, hits in rankings.items()))
        write_jsonl(output / "per_query.jsonl", per_query)
        atomic_json(output / "metrics.json", metrics)
        atomic_json(output / "manifest.json", {"split": self.split, "variant": variant,
                    "experiment": self.catalog.systems[name], "input_hashes": self.input_hashes(variant),
                    **provenance})
        self.catalog.write_report()
        print(f"{self.split}/{variant}/{name}: nDCG@10={metrics['macro']['nDCG@10']:.4f}", flush=True)

    def fuse(self, variant, names):
        spec = self.catalog.systems
        sources = spec[names[0]]["sources"]
        left, right = [self.source(variant, name) for name in sources]
        rankings = {name: {} for name in names}
        for lrow, rrow in zip(rows(left[0]), rows(right[0]), strict=True):
            qid = lrow["query_id"]
            if qid != rrow["query_id"] or qid in rankings[names[0]]:
                raise ValueError("RRF sources differ in query order or contain duplicate queries")
            for name in names:
                rankings[name][qid] = rrf(lrow["first_stage"], rrow["first_stage"],
                                          alpha=spec[name]["bm25_weight"], c=spec[name]["c"], top_k=100)
        indexes = {**left[1]["indexes"], **right[1]["indexes"]}
        hashes = {name: source[1]["outputs"]["scores.jsonl"] for name, source in zip(sources, (left, right))}
        for name in names:
            self.save(variant, name, rankings[name], {"indexes": indexes, "candidate_scores_sha256": hashes})

    def rerank(self, variant, names):
        settings = self.catalog.settings
        definitions = self.catalog.systems
        source_name = definitions[names[0]]["source"]
        source_path, source = self.source(variant, source_name)
        params = {**settings["reranker"], "batch_size": definitions[names[0]].get(
                  "batch_size", settings["reranker"]["batch_size"])}
        fields = settings["variants"][variant]
        plans = {name: RerankPlan.from_config({**params, "queries": fields, "depth": definitions[name]["depth"],
                 "fusion": {"method": "minmax", "weights": definitions[name]["weights"]}},
                 settings["retrieval"]["top_k"]) for name in names}
        depths = {branch: max(plan.depth for plan in plans.values() if branch in plan.queries)
                  for branch in fields if any(branch in plan.queries for plan in plans.values())}
        records = unique(({"query_id": row["query_id"], "hits": row["first_stage"][:100],
                           "signals": row.get("rerank_signals", {})} for row in rows(source_path)), "query_id")
        if records.keys() != self.queries.keys() or any(len(row["hits"]) != 100 for row in records.values()):
            raise ValueError("Reranking requires 100 candidates per query")
        queries = self.queries
        if variant != "english":
            translated = unique(read_jsonl(self.variants_file), "query_id")
            if translated.keys() != queries.keys():
                raise ValueError("Translated variants do not cover the frozen queries")
            queries = {qid: {**query, **{field: translated[qid][field] for field in fields.values()}}
                       for qid, query in queries.items()}
        cache = self.catalog.directory(self.split, variant, "score-cache")
        args = SimpleNamespace(output=cache, device=self.catalog.device, batch_size=params["batch_size"],
                               block_size=params["block_size"])
        model, docs = None, None
        signals, score_sources = {}, {}
        ce = source.get("config", {}).get("reranker", {})
        source_hash = source["outputs"]["scores.jsonl"]
        for branch, depth in depths.items():
            field = fields[branch]
            compatible = (ce.get("queries", {}).get(branch) == field and all(ce.get(key) == params[key]
                          for key in ("model", "revision", "score_mode", "max_length", "batch_size")))
            reused = min(ce["depth"], depth) if compatible else 0
            scores = {qid: {did: row["signals"][branch][did] for did, _ in row["hits"][:reused]}
                      for qid, row in records.items()}
            expected = {"query_field": field, "source_scores_sha256": source_hash,
                        "input_hashes": self.input_hashes(variant), "activation": "Sigmoid", "device": args.device,
                        **{key: params[key] for key in ("model", "revision", "max_length", "batch_size", "block_size")}}
            score_sources[branch] = [source_hash] if reused else []
            while reused < depth:
                matches = sorted(cache.glob(f"{branch}-*/manifest.json"), reverse=True)
                segment = None
                for manifest in matches:
                    _, start, end = manifest.parent.name.split("-")
                    start, end = int(start), int(end)
                    meta = read_json(manifest)
                    if start <= reused < end and all(meta["config"].get(k) == v for k, v in expected.items()):
                        segment = start, end, manifest.parent
                        break
                if segment is None:
                    start, end = reused, depth
                    name = f"{branch}-{start:03d}-{end:03d}"
                    candidates = {qid: row["hits"][start:end] for qid, row in records.items()}
                    legacy = next((checkpoint for system in names if
                                   (checkpoint := self.catalog.legacy_checkpoint(self.split, variant, system))), None)
                    if legacy and self.seed_checkpoint(legacy, cache / name, expected, start, end):
                        print(f"{variant}/{branch}: reusing previous CE blocks", flush=True)
                    if model is None:
                        wanted = {did for row in records.values() for did, _ in row["hits"]}
                        docs = {row["doc_id"]: row["contents"] for row in rows(self.data / "corpus.jsonl")
                                if row["doc_id"] in wanted}
                        model = CrossEncoderReranker(params, next(iter(plans.values())), args.device).model
                        if type(model.activation_fn).__name__ != "Sigmoid":
                            raise ValueError("The frozen presets require sigmoid CE scores")
                    score_task(args, model, name, source, field, queries, docs, candidates,
                               expected["input_hashes"], params, depth=end)
                    segment = start, end, cache / name
                start, end, folder = segment
                score_sources[branch].append(self.read_segment(folder, records, scores, start, end))
                reused = end
            signals[branch] = scores
        for name, plan in plans.items():
            rankings = {qid: plan.fuse(row["hits"], {branch: signals[branch][qid] for branch in plan.queries})
                        for qid, row in records.items()}
            self.save(variant, name, rankings, {"indexes": source["indexes"], "reranker": params,
                      "device": self.catalog.device,
                      "candidate_scores_sha256": source_hash,
                      "reranker_scores_sha256": {branch: score_sources[branch] for branch in plan.queries}})

    @staticmethod
    def seed_checkpoint(source, target, expected, start, end):
        config = read_json(source / "config.json")
        previous_start = 50 if source.name == "chinese_tail" else 0
        if start != previous_start or end != config["depth"] or any(
                config.get(key) != value for key, value in expected.items()):
            return False
        blocks = target / "blocks"
        blocks.mkdir(parents=True, exist_ok=True)
        for block in (source / "blocks").glob("*.json"):
            if not (blocks / block.name).exists():
                copyfile(block, blocks / block.name)
        return True

    @staticmethod
    def read_segment(folder, records, scores, start, end):
        path = folder / "scores.jsonl"
        metadata = read_json(folder / "manifest.json")
        digest = file_hash(path)
        if metadata["scores_sha256"] != digest or metadata["config"]["depth"] != end:
            raise ValueError(f"Invalid reranker cache: {folder}")
        cached = unique(read_jsonl(path), "query_id")
        if cached.keys() != records.keys():
            raise ValueError(f"Incomplete query coverage: {folder}")
        for qid, row in cached.items():
            expected = records[qid]["hits"][start:end]
            if row["first_stage"] != expected or set(row["rerank_scores"]) != {did for did, _ in expected}:
                raise ValueError(f"Unexpected cached candidates for {qid}: {folder}")
            scores[qid].update(row["rerank_scores"])
        return digest

    def run(self, jobs):
        import fcntl

        os.environ.setdefault("JAVA_HOME", str(Path(sys.prefix) / "lib/jvm"))
        os.environ.setdefault("OPENAI_API_KEY", "dummy")
        os.environ.setdefault("OMP_NUM_THREADS", "4")
        for variant, entries in groupby(jobs, key=lambda job: job[0]):
            path = self.catalog.directory(self.split, variant, ".lock")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError(f"A run is active for {self.split}/{variant}") from None
                pending = []
                for _, name in entries:
                    existing = self.lookup(variant, name)
                    if existing:
                        print(f"{self.split}/{variant}/{name}: using {self.catalog.display(existing[0])}", flush=True)
                    else:
                        pending.append(name)
                groups = {}
                for name in pending:
                    spec = self.catalog.systems[name]
                    method = spec["method"]
                    if method in ("bm25", "dense"):
                        self.retrieve(variant, name)
                    else:
                        key = method, tuple(spec.get("sources", ())), spec.get("source"), spec.get("batch_size")
                        groups.setdefault(key, []).append(name)
                for (method, *_), names in groups.items():
                    if method == "rrf":
                        self.fuse(variant, names)
                    else:
                        self.rerank(variant, names)
