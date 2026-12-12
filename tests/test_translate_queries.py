import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


path = Path(__file__).resolve().parents[1] / "scripts" / "translate_queries.py"
spec = importlib.util.spec_from_file_location("translate_queries", path)
translation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(translation)


def test_forward_response_keeps_natural_and_can_repair_unescaped_quotes():
    raw = ('{"zh_full":"提示 "Permission denied"", "zh_mixed":"提示 "Permission denied"", '
           '"zh_natural":"为什么报 "Permission denied"？"}')
    parsed = translation.parse_fwd(raw)
    assert parsed["zh_natural"] == '为什么报 "Permission denied"？'
    assert parsed["json_repaired"] is True
    with pytest.raises(ValueError, match="expected exactly"):
        translation.parse_fwd('{"zh_full":"原文", "zh_mixed":"混合"}')
    with pytest.raises(ValueError, match="missing or empty translation: zh_natural"):
        translation.parse_fwd('{"zh_full":"原文", "zh_mixed":"混合", "zh_natural":" "}')


def test_v3_translation_writes_three_variants_and_reuses_matching_requests(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    legacy = data / "query_variants.jsonl"
    legacy.write_text('{"query_id":"unix:1","zh_full":"旧翻译"}\n', encoding="utf-8")
    queries = data / "queries.jsonl"

    def write_query(title):
        row = {"query_id": "unix:1", "split": "dev", "en_orig": title}
        queries.write_text(json.dumps(row) + "\n", encoding="utf-8")

    calls = []

    def fake_chat(client, model, prompt, temperature, *, provider):
        calls.append((client.base_url, model, prompt))
        if model == "forward-model":
            term = "提交" if "How do I undo a commit?" in prompt else "变基"
            return json.dumps({"zh_full": f"怎么撤销{term}？", "zh_mixed": f"怎么撤销这个{term}？",
                               "zh_natural": f"Git 里怎么撤销{term}？"})
        if model == "unavailable-model":
            raise RuntimeError("cloud service unavailable")
        responses = {"怎么撤销提交？": "How to undo a commit?", "怎么撤销这个提交？": "How to undo this commit?",
                     "Git 里怎么撤销提交？": "How to undo a commit in Git?"}
        return responses.get(prompt.split("\n\n")[-1], "How to undo a rebase?")

    monkeypatch.setattr(translation, "make_client", lambda url, _, **kw: SimpleNamespace(base_url=url))
    monkeypatch.setattr(translation, "chat", fake_chat)
    argv = ["translate_queries.py", "--queries", str(queries), "--workers", "1", "--split", "dev",
            "--fwd-model", "forward-model", "--fwd-base-url", "https://a.example/v1",
            "--back-model", "back-model", "--back-base-url", "https://b.example/v1"]
    monkeypatch.setattr(sys, "argv", argv + ["--limit", "1"])
    write_query("How do I undo a commit?")
    translation.main()
    trial = json.loads((data / "query_variants_v3_limit1.jsonl").read_text(encoding="utf-8"))
    assert trial["zh_natural"] == "Git 里怎么撤销提交？"
    assert trial["mt_plain_natural"] == "How to undo a commit in Git?"
    assert [url for url, _, _ in calls] == ["https://a.example/v1"] + ["https://b.example/v1"] * 3
    assert all("How do I undo a commit?" not in prompt for _, _, prompt in calls[1:])

    calls.clear()
    monkeypatch.setattr(sys, "argv", argv)
    translation.main()
    output = data / "query_variants_v3.jsonl"
    assert json.loads(output.read_text(encoding="utf-8")) == trial
    assert calls == []

    write_query("How do I undo a rebase?")
    translation.main()
    assert len(calls) == 4
    updated = output.read_text(encoding="utf-8")
    assert json.loads(updated)["mt_plain_natural"] == "How to undo a rebase?"
    qa = json.loads((data / "query_variants_v3_report.jsonl").read_text(encoding="utf-8"))
    assert qa["zh_natural"] == "Git 里怎么撤销变基？"
    assert json.loads(legacy.read_text(encoding="utf-8"))["zh_full"] == "旧翻译"

    argv[argv.index("back-model")] = "unavailable-model"
    with pytest.raises(SystemExit, match="Completed 0/1 variants"):
        translation.main()
    assert output.read_text(encoding="utf-8") == updated


def test_separate_portkey_stages_use_responses_and_only_their_own_models(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PORTKEY_API_KEY", "test-key")
    query = tmp_path / "queries.jsonl"
    query.write_text('{"query_id":"unix:1","split":"dev","en_orig":"How do I undo a commit?"}\n')
    clients, calls = [], []
    chinese = {"zh_full": "如何撤销提交？", "zh_mixed": "如何撤销 commit？", "zh_natural": "Git 提交怎么撤销？"}

    def respond(**kwargs):
        calls.append(kwargs)
        answer = json.dumps(chinese) if kwargs["model"] == "forward" else "How do I undo a commit?"
        return SimpleNamespace(output_text=answer)

    def fake_openai(**kwargs):
        clients.append(kwargs)
        return SimpleNamespace(base_url=kwargs["base_url"], responses=SimpleNamespace(create=respond))

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=fake_openai))
    cli = ["translate_queries.py", "--queries", str(query), "--workers", "1"]
    monkeypatch.setattr(sys, "argv", cli + ["--stage", "fwd", "--fwd-provider", "portkey",
                                          "--fwd-model", "forward", "--limit", "1"])
    translation.main()
    fwd_path = tmp_path / "data/query_variants_v3_fwd_limit1.jsonl"
    row = json.loads(fwd_path.read_text())
    assert row == {"query_id": "unix:1", **chinese, "fwd_model": "forward"}
    assert clients == [{"api_key": "unused", "base_url": "https://api.portkey.ai/v1",
                        "default_headers": {"x-portkey-api-key": "test-key"}}]
    assert len(calls) == 1 and set(calls[0]) == {"model", "input"}
    assert calls[0]["model"] == "forward"
    assert not (tmp_path / "data/translation_cache_v3/back.jsonl").exists()

    calls.clear()
    monkeypatch.setattr(sys, "argv", cli + ["--stage", "back", "--fwd-input", str(fwd_path),
                                          "--back-provider", "portkey", "--back-model", "backward"])
    translation.main()
    assert [call["model"] for call in calls] == ["backward"] * 3
    assert [call["input"].split("\n\n")[-1] for call in calls] == list(chinese.values())
    output = json.loads((tmp_path / "data/query_variants_v3_back.jsonl").read_text())
    assert output["mt_plain_natural"] == "How do I undo a commit?"
