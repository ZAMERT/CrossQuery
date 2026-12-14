import pytest

from si650_retrieval.experiment_catalog import DEFAULT_CATALOG, METRICS, ExperimentCatalog, read_json, same_index
from si650_retrieval.experiment_import import import_results
from si650_retrieval.io import file_hash, write_json, write_jsonl


@pytest.fixture
def teammate_results(tmp_path):
    settings = read_json(DEFAULT_CATALOG)
    settings.update(project_root=str(tmp_path), data="data", outputs="runs")
    settings["splits"]["test"] = {"queries": 1, "variants": "data/variants.jsonl"}
    config_path = tmp_path / "catalog.json"
    write_json(config_path, settings)
    catalog = ExperimentCatalog(config_path, "bge-m3-2048")
    data = tmp_path / "data"
    write_jsonl(data / "corpus.jsonl", [{"doc_id": "unix:d"}])
    write_jsonl(data / "queries.jsonl", [{"query_id": "unix:q", "forum": "unix", "split": "test"}])
    write_jsonl(data / "variants.jsonl", [{"query_id": "unix:q", "zh_mixed": "中文", "mt_plain_mixed": "english"}])
    (data / "qrels.tsv").write_text("unix:q\t0\tunix:d\t1\n")
    inputs = {name: file_hash(data / name) for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")}
    inputs["variants"] = file_hash(data / "variants.jsonl")
    dense = {"backend": "dense", "max_length": 2048, "corpus_sha256": inputs["corpus.jsonl"]}
    lexical = {"backend": "pyserini", "corpus_sha256": inputs["corpus.jsonl"]}
    bundle = tmp_path / "received"
    values = {metric: 1.0 for metric in METRICS}
    metrics = {"query_count": 1, "macro": values, "per_forum": {"unix": values}}
    for name, method, fields, index, fingerprint in (
        ("bm25_mt", "bm25", {"lexical_query": "mt_plain_mixed"}, {"lexical": lexical}, "bm25-scores"),
        ("dense_zh", "dense", {"dense_query": "zh_mixed", "query_max_length": 256}, {"dense": dense}, "dense-scores"),
    ):
        folder = bundle / "mixed" / name
        write_json(folder / "manifest.json", {"input_hashes": inputs, "indexes": index,
                   "config": {"split": "test", "method": method, "top_k": 1000, "seed": 650, **fields},
                   "outputs": {"scores.jsonl": fingerprint}})
        write_json(folder / "metrics.json", metrics)
        write_jsonl(folder / "per_query.jsonl", [{"query_id": "unix:q", "forum": "unix", **values}])
    folder = bundle / "mixed" / "hybrid_a025"
    write_json(folder / "manifest.json", {"split": "test", "method": "rrf", "input_hashes": inputs,
               "bm25_weight": 0.25, "c": 60, "scores_sha256": ["bm25-scores", "dense-scores"]})
    write_json(folder / "metrics.json", metrics)
    write_jsonl(folder / "per_query.jsonl", [{"query_id": "unix:q", "forum": "unix", **values}])
    return catalog, bundle


def test_import_validates_and_reports_teammate_results(teammate_results):
    catalog, bundle = teammate_results
    jobs = catalog.select(["mixed"], None)
    assert import_results(catalog, bundle, ["test"], jobs) == 3
    state, path = catalog.result("test", "mixed", "hybrid-rrf-tuned")
    assert state == "imported"
    assert read_json(path / "metrics.json")["macro"]["nDCG@10"] == 1
    assert read_json(path / "import.json")["indexes"]["dense"]["max_length"] == 2048
    assert "mixed | hybrid-rrf-tuned | imported | 1.0000" in catalog.write_report().read_text()
    assert import_results(catalog, bundle, ["test"], jobs) == 0


def test_wrong_index_rejects_bundle_before_saving_any_rows(teammate_results):
    catalog, bundle = teammate_results
    path = bundle / "mixed/dense_zh/manifest.json"
    metadata = read_json(path)
    metadata["indexes"]["dense"]["max_length"] = 512
    write_json(path, metadata)
    with pytest.raises(ValueError, match="incompatible dense index"):
        import_results(catalog, bundle, ["test"], catalog.select(["mixed"], None))
    assert catalog.result("test", "mixed", "translate-bm25")[0] == "pending"


def test_rebuilt_lucene_requires_the_same_collection_and_settings():
    metadata = {"backend": "pyserini", "forums": ["unix"], "corpus_sha256": "corpus", "k1": 0.9, "b": 0.4}
    collection = "unix_collection/docs.jsonl"
    original = {**metadata, "artifacts": {collection: "input", "unix/segments_1": "old"}}
    rebuilt = {**metadata, "artifacts": {collection: "input", "unix/segments_1": "new"}}
    assert same_index(original, rebuilt)
    assert not same_index(original, {**rebuilt, "b": 0.2})
    assert not same_index(original, {**rebuilt, "artifacts": {collection: "different"}})
