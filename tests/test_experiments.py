from pathlib import Path
from types import SimpleNamespace

import pytest

from si650_retrieval.experiment_catalog import DEFAULT_CATALOG, ExperimentCatalog, read_json
from si650_retrieval.experiment_runs import ExperimentRuns
from si650_retrieval.io import file_hash, write_json, write_jsonl


def test_named_runs_share_candidates_and_resume_scores(tmp_path, monkeypatch):
    config = read_json(DEFAULT_CATALOG)
    config.update(project_root=str(tmp_path), data="data", outputs="runs")
    config["splits"]["dev"] = {"queries": 1, "variants": "data/variants.jsonl"}
    path = tmp_path / "catalog.json"
    write_json(path, config)
    catalog = ExperimentCatalog(path, "bge-m3-2048", device="cpu")
    data = tmp_path / "data"
    hits = [[f"unix:d{i:03d}", float(100 - i)] for i in range(100)]
    write_jsonl(data / "corpus.jsonl", [{"doc_id": did, "contents": did} for did, _ in hits])
    write_jsonl(data / "queries.jsonl", [{"query_id": "unix:q", "forum": "unix", "split": "dev"}])
    write_jsonl(data / "variants.jsonl", [{"query_id": "unix:q", "zh_mixed": "中文", "mt_plain_mixed": "english"}])
    (data / "qrels.tsv").write_text("unix:q\t0\tunix:d000\t1\n")
    for name, max_length in (("cqadupstack_dense", 512), ("cqadupstack_dense_2048", 2048)):
        write_json(tmp_path / "indexes" / name / "manifest.json", {"backend": "dense", "max_length": max_length})
    assert catalog.dense_index().name == "cqadupstack_dense_2048"
    assert ExperimentCatalog(path, "bge-m3-512").dense_index().name == "cqadupstack_dense"
    with pytest.raises(ValueError, match="--allow-test"):
        ExperimentRuns(catalog, "test", False)

    executed, scored = [], []

    def fake_execute(config_path, allow_test):
        run = read_json(config_path)
        executed.append(run)
        assert not allow_test
        output = Path(run["output"])
        scores = output / "scores.jsonl"
        write_jsonl(scores, [{"query_id": "unix:q", "first_stage": hits}])
        write_json(output / "metrics.json", {"query_count": 1, "macro": {"nDCG@10": 1.0}})
        write_json(output / "manifest.json", {"config": run, "input_hashes": engine.input_hashes("mixed"),
                   "indexes": engine.indexes, "outputs": {"scores.jsonl": file_hash(scores)}})

    def fake_score(args, model, label, source, field, queries, docs, candidates, inputs, reranker, *, depth):
        scored.append((field, depth, len(candidates["unix:q"])))
        folder = args.output / label
        path = folder / "scores.jsonl"
        write_jsonl(path, [{"query_id": qid, "first_stage": ranks, "rerank_scores": dict(ranks)}
                           for qid, ranks in candidates.items()])
        write_json(folder / "manifest.json", {"config": {"depth": depth, "query_field": field,
                   "activation": "Sigmoid", "source_scores_sha256": source["outputs"]["scores.jsonl"],
                   "input_hashes": inputs, "device": args.device,
                   **{key: reranker[key] for key in ("model", "revision", "max_length", "block_size", "batch_size")}},
                   "scores_sha256": file_hash(path)})

    engine = ExperimentRuns(catalog, "dev", False)
    monkeypatch.setattr("si650_retrieval.experiment_runs.execute", fake_execute)
    monkeypatch.setattr("si650_retrieval.experiment_runs.score_task", fake_score)
    sigmoid = type("Sigmoid", (), {})()
    monkeypatch.setattr("si650_retrieval.experiment_runs.CrossEncoderReranker",
                        lambda *args: SimpleNamespace(model=SimpleNamespace(activation_fn=sigmoid)))
    engine.run(catalog.select(["mixed"], ["crossquery-quality", "crossquery-balanced"]))
    engine.run(catalog.select(["mixed"], ["crossquery-fast", "rerank-chinese"]))
    engine.run(catalog.select(["mixed"], ["crossquery-quality", "crossquery-balanced", "rerank-chinese"]))
    assert len(executed) == 1 and executed[0]["dense_query"] == "mt_plain_mixed"
    assert scored == [("zh_mixed", 50, 50), ("mt_plain_mixed", 50, 50), ("zh_mixed", 100, 50)]
    report = catalog.write_report().read_text()
    assert "mixed | crossquery-quality | complete | 1.0000" in report
    assert "(dev/mixed/crossquery-quality/metrics.json)" in report
    assert "(dev/mixed/crossquery-quality/per_query.jsonl)" in report
    assert "| test | mixed | crossquery-quality | pending | — | — | — | — |" in report
    assert "Archived analyses" not in report


def test_previous_blocks_can_be_resumed_without_modifying_originals(tmp_path):
    source = tmp_path / "chinese_tail"
    destination = tmp_path / "zh-050-100"
    expected = {"query_field": "zh_natural", "source_scores_sha256": "original"}
    write_json(source / "config.json", {**expected, "depth": 100})
    write_json(source / "blocks/0000.json", {"pairs": [["q", "d", 0.2, 0.6]]})
    assert not ExperimentRuns.seed_checkpoint(source, destination, {**expected, "query_field": "different"}, 50, 100)
    assert not ExperimentRuns.seed_checkpoint(source, destination, expected, 0, 100)
    assert ExperimentRuns.seed_checkpoint(source, destination, expected, 50, 100)
    assert read_json(destination / "blocks/0000.json") == read_json(source / "blocks/0000.json")
