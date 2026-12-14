"""Resolve registered experiment names, index profiles, outputs, and saved runs."""

import json
from os.path import relpath
from pathlib import Path
from tempfile import NamedTemporaryFile


DEFAULT_CATALOG = Path(__file__).resolve().parents[2] / "configs/experiments/v3.json"
METRICS = ("nDCG@10", "MRR@10", "Recall@100")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def same_index(expected, actual):
    if expected == actual:
        return True
    if expected.get("backend") != "pyserini" or actual.get("backend") != "pyserini":
        return False
    if {k: v for k, v in expected.items() if k != "artifacts"} != {
            k: v for k, v in actual.items() if k != "artifacts"}:
        return False
    # Lucene rebuilds can assign different segment IDs to the same indexed collection.
    expected_files, actual_files = expected.get("artifacts", {}), actual.get("artifacts", {})
    collections = [f"{forum}_collection/docs.jsonl" for forum in expected.get("forums", [])]
    return bool(collections) and all(expected_files.get(path) and expected_files[path] == actual_files.get(path)
                                     for path in collections)


class ExperimentCatalog:
    def __init__(self, path, index, tag=None, device=None):
        self.settings = read_json(path)
        self.root = (Path(path).resolve().parent / self.settings["project_root"]).resolve()
        if index not in self.settings["indexes"]:
            raise ValueError(f"Unknown index profile {index!r}. Choose from {', '.join(self.settings['indexes'])}")
        self.index = index
        if tag and (not tag[0].isalnum() or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in tag)):
            raise ValueError("Use a lowercase tag with letters, digits and hyphens")
        self.tag = tag
        self.device = device or self.settings["retrieval"]["device"]
        name = self.index if not tag else f"{self.index}--{tag}"
        self.output = self.root / self.settings["outputs"] / self.settings["name"] / name
        self.systems = self.settings["systems"]

    def dense_index(self):
        profile = self.settings["indexes"][self.index]
        for entry in profile["paths"]:
            path = self.root / entry
            manifest = path / "manifest.json"
            if manifest.is_file():
                meta = read_json(manifest)
                if meta.get("backend") == "dense" and meta.get("max_length") == profile["max_length"]:
                    return path
        return None

    def select(self, variants, systems):
        variants = tuple(dict.fromkeys(variants or self.settings["variants"]))
        requested = tuple(dict.fromkeys(systems or self.systems))
        invalid = set(requested) - self.systems.keys()
        if invalid:
            raise ValueError(f"Unknown systems: {', '.join(sorted(invalid))}. Run experiment list.")
        jobs = [(variant, name) for variant in variants for name in requested
                if (variant == "english") == (self.systems[name]["scope"] == "english")]
        if not jobs or (systems and set(requested) - {name for _, name in jobs}):
            raise ValueError("A selected system has no compatible query variant")
        return jobs

    def directory(self, split, variant, system):
        return self.output / split / variant / system

    def imported_directory(self, split, variant, system):
        return self.output / "imported" / split / variant / system

    def legacy_paths(self, split, variant, system):
        if self.tag or self.index != "bge-m3-2048":
            return []
        prefix = self.root / "runs/repro-v3"
        spec = self.systems[system]
        if split == "dev" and spec.get("legacy") and (spec["method"] != "rerank" or variant == "natural"):
            return [(prefix / "runs/dev" / spec["legacy"].format(variant=variant)).resolve()]
        if split == "test" and variant in ("natural", "english"):
            name = spec.get("legacy_test") or spec.get("legacy")
            return [prefix / "p2/test" / name.format(variant=variant)] if name else []
        if split == "test" and spec.get("suite_legacy"):
            name = spec["suite_legacy"]
            return [prefix / "p2" / suite / variant / name for suite in ("test_variants_2048", "test_variants")]
        return []

    def historical(self, split, variant, system):
        for directory in self.legacy_paths(split, variant, system):
            if not self.complete(directory):
                continue
            manifest = read_json(directory / "manifest.json")
            if manifest.get("config", manifest).get("split") != split:
                continue
            dense = manifest.get("indexes", {}).get("dense")
            if dense is None and self.systems[system]["method"] != "bm25":
                parent = directory.parent
                source = parent / ("quality" if variant == "natural" else
                                   "dense_en" if variant == "english" else "dense_mt") / "manifest.json"
                if source.is_file():
                    dense = read_json(source).get("indexes", {}).get("dense")
            if self.systems[system]["method"] != "bm25" and (
                    dense is None or dense.get("max_length") != self.settings["indexes"][self.index]["max_length"]):
                continue
            return directory
        return None

    def legacy_checkpoint(self, split, variant, system):
        if self.tag or self.index != "bge-m3-2048" or split != "test":
            return None
        legacy = {("natural", "rerank-chinese"): "chinese_tail", ("english", "rerank-english"): "english_ce"}
        if key := legacy.get((variant, system)):
            path = self.root / "runs/repro-v3/p2/test/score_cache" / key
            if (path / "config.json").is_file():
                return path
        return None

    @staticmethod
    def complete(path):
        return (path / "metrics.json").is_file() and (path / "manifest.json").is_file()

    def result(self, split, variant, system):
        path = self.directory(split, variant, system)
        if self.complete(path):
            if any(old.is_symlink() and old.resolve() == path.resolve()
                   for old in self.legacy_paths(split, variant, system)):
                return "saved", path
            return "complete", path
        historical = self.historical(split, variant, system)
        if historical:
            return "saved", historical
        imported = self.imported_directory(split, variant, system)
        if self.complete(imported) and (imported / "import.json").is_file():
            return "imported", imported
        checkpoint = self.legacy_checkpoint(split, variant, system)
        if checkpoint:
            return "resumable", checkpoint
        if path.exists():
            return "incomplete", path
        if self.systems[system]["method"] == "rerank":
            cache = path.parent / "score-cache"
            if any(cache.glob("*/blocks/*.json")):
                return "resumable", cache
        return "pending", path

    def display(self, path):
        return str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)

    def describe(self, name):
        spec = self.systems[name]
        if spec["method"] == "rerank":
            weights = " / ".join(f"{spec['weights'].get(k, 0):.0%}" for k in ("dense", "zh", "en"))
            return f"RR{spec['depth']} Min-Max, Dense / ZH CE / EN CE {weights}"
        if spec["method"] == "rrf":
            return f"Hybrid RRF, BM25 {spec['bm25_weight']:.0%}, c={spec['c']}"
        return f"{spec['method'].upper()}, {spec['query']} query"

    def table(self, splits, jobs, link_from=None):
        lines = ["| Split | Variant | System | Status | nDCG@10 | MRR@10 | Recall@100 | Result files |",
                 "|---|---|---|---|---:|---:|---:|---|"]
        for split in splits:
            for variant, system in jobs:
                state, path = self.result(split, variant, system)
                complete = state in ("complete", "saved", "imported")
                metrics = path / "metrics.json"
                values = read_json(metrics)["macro"] if complete else {}
                scores = " | ".join(f"{values[key]:.4f}" if key in values else "—" for key in METRICS)
                location = f"`{self.display(metrics)}`" if complete else "—"
                if link_from and complete:
                    links = [f"[{self.display(metrics)}]({relpath(metrics, link_from)})"]
                    for name in ("per_query.jsonl", "manifest.json"):
                        if (file := path / name).is_file():
                            links.append(f"[{name}]({relpath(file, link_from)})")
                    location = " · ".join(links)
                lines.append(f"| {split} | {variant} | {system} | {state} | {scores} | {location} |")
        return "\n".join(lines)

    def write_report(self):
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / "summary.md"
        text = f"# {self.settings['name']} · {self.index} experiment results\n\n"
        text += "Result links are relative to this report. Use `experiment plan` to see planned output directories.\n\n"
        text += self.table(self.settings["splits"], self.select(None, None), link_from=self.output)
        archived = []
        for title, entry in self.settings.get("history", {}).items():
            if (historical_path := self.root / entry).exists():
                archived.append(f"- [{title}]({relpath(historical_path, self.output)})")
        if archived:
            text += "\n\n## Archived analyses\n\n" + "\n".join(archived)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.output, delete=False) as stream:
            stream.write(text + "\n")
        Path(stream.name).replace(path)
        return path
