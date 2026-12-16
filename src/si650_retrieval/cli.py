import argparse
import json
import sys
from pathlib import Path

from .data import FORUMS, export_beir, prepare
from .experiment_catalog import DEFAULT_CATALOG, ExperimentCatalog
from .indexing import build_index
from .pipeline import execute


def experiment_command(args):
    if args.action == "run" and args.config:
        if args.split or args.variant or args.system or args.tag or args.device:
            raise ValueError("A standalone config specifies its own split, fields, device, and output")
        return execute(args.config, args.allow_test)
    catalog = ExperimentCatalog(args.catalog, args.index, args.tag, getattr(args, "device", None))
    if args.action == "list":
        print("Variants: " + ", ".join(catalog.settings["variants"]))
        print("Index profiles: " + ", ".join(catalog.settings["indexes"]))
        for name in catalog.systems:
            print(f"{name:20} {catalog.describe(name)} ({catalog.systems[name]['scope']})")
        return
    jobs = catalog.select(args.variant, args.system)
    if args.action == "plan":
        if (index := catalog.dense_index()) is None:
            paths = catalog.settings["indexes"][catalog.index]["paths"]
            print(f"Dense index {catalog.index}: not found ({', '.join(paths)})")
        else:
            print(f"Dense index {catalog.index}: {catalog.display(index)}")
        for variant, name in jobs:
            state, path = catalog.result(args.split, variant, name)
            spec = catalog.systems[name]
            sources = spec.get("sources") or ([spec["source"]] if "source" in spec else [])
            dependencies = f" · uses {', '.join(sources)}" if sources else ""
            print(f"{args.split}/{variant}/{name} · {state} · {catalog.display(path)}{dependencies}")
        return
    if args.action == "status":
        print(catalog.table([args.split] if args.split else catalog.settings["splits"], jobs))
        if args.write_report:
            print(f"\nReport: {catalog.display(catalog.write_report())}")
        return
    if args.action == "import":
        from .experiment_import import import_results

        count = import_results(catalog, args.source, [args.split] if args.split else catalog.settings["splits"], jobs)
        print(f"Imported {count} result(s). Report: {catalog.display(catalog.write_report())}")
        return
    if not args.split:
        raise ValueError("Choose --split dev or --split test, or provide --config")
    from .experiment_runs import ExperimentRuns

    ExperimentRuns(catalog, args.split, args.allow_test).run(jobs)
    print(f"Report: {catalog.display(catalog.write_report())}")


def main():
    parser = argparse.ArgumentParser(description="SI650 reproducible retrieval pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="Download/export CQADupStack with ir_datasets")
    export.add_argument("--output", required=True)
    export.add_argument("--forums", nargs="+", choices=FORUMS, default=list(FORUMS))
    prep = sub.add_parser("prepare", help="Validate, clean, and split a local JSONL dataset")
    prep.add_argument("--source", required=True)
    prep.add_argument("--output", required=True)
    prep.add_argument("--seed", type=int, default=650)
    prep.add_argument("--dev-fraction", type=float, default=0.2)
    index = sub.add_parser("index", help="Build a corpus-bound retrieval index")
    index.add_argument("--corpus", required=True)
    index.add_argument("--output", required=True)
    index.add_argument("--backend", choices=("bm25", "pyserini", "dense"), default="bm25")
    index.add_argument("--model", default="BAAI/bge-m3")
    index.add_argument("--revision")
    index.add_argument("--device")
    index.add_argument("--max-length", type=int, default=2048)
    index.add_argument("--batch-size", type=int, default=8)
    run = sub.add_parser("run", help="Retrieve, optionally fuse/rerank, and evaluate")
    run.add_argument("--config", required=True)
    run.add_argument("--allow-test", action="store_true")
    experiment = sub.add_parser("experiment", help="List, plan, run, import, and review experiments")
    actions = experiment.add_subparsers(dest="action", required=True)
    for action, help_text in (("list", "Show registered experiment names"), ("plan", "Preview selected runs"),
                              ("status", "Show saved metrics and pending runs"), ("run", "Run or resume experiments"),
                              ("import", "Validate and import results from another machine")):
        command = actions.add_parser(action, help=help_text)
        command.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
        command.add_argument("--index", default="bge-m3-2048")
        command.add_argument("--tag", help="Use a separate output namespace")
        if action != "list":
            command.add_argument("--split", choices=("dev", "test"), required=action == "plan")
            command.add_argument("--variant", choices=("natural", "full", "mixed", "english"), nargs="+")
            command.add_argument("--system", nargs="+", help="System IDs from experiment list")
        if action == "run":
            command.add_argument("--allow-test", action="store_true")
            command.add_argument("--device", choices=("cpu", "cuda"))
            command.add_argument("--config", type=Path, help="Run a standalone pipeline JSON config")
        if action == "status":
            command.add_argument("--write-report", action="store_true")
        if action == "import":
            command.add_argument("--source", type=Path, required=True, help="Extracted result directory")
    search = sub.add_parser("search", help="Interactive Chinese-to-English technical search")

    search.add_argument("--preset", choices=("fast", "balanced", "quality"), default="fast")

    search.add_argument("--forum", choices=("all", *FORUMS), default="all")

    search.add_argument("--query")
    search.add_argument("--top-k", type=int, default=10)
    search.add_argument("--device", choices=("cpu", "cuda"))
    search.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    search.add_argument("--index", type=Path)

    search.add_argument("--translation-model", default="gemma3:12b")

    search.add_argument("--base-url", default="http://localhost:11434/v1")

    search.add_argument("--api-key-env", default="BACK_API_KEY")
    args = parser.parse_args()
    try:
        if args.command == "export":
            export_beir(args.output, args.forums)
            result = {"output": args.output}
        elif args.command == "prepare":
            result = prepare(args.source, args.output, args.seed, args.dev_fraction)
        elif args.command == "index":
            result = build_index(args.corpus, args.output, args.backend, args.model, args.revision,
                                 args.device, args.max_length, args.batch_size)
        elif args.command == "run":
            result = execute(args.config, args.allow_test)
        elif args.command == "search":
            from .interactive import interactive_command

            result = interactive_command(args)
        else:
            result = experiment_command(args)
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, RuntimeError, ImportError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
