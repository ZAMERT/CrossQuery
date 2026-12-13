"""Verify v3 Plain MT and run the two local prompt-only dev treatments."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from translate_queries import BACK_PROMPT, MT_FIELDS, PROMPT_VERSION, chat, run_step
from si650_retrieval.io import file_hash, read_jsonl, unique, write_json, write_jsonl


MODEL = "gemma3:12b"
MODEL_DIGEST = "b92b218582c521ba287f38f1d6057dcd3c6cbff036f13cac97b5d861f5e58ec3"
OLLAMA = "http://127.0.0.1:11434"
BASE_URL = f"{OLLAMA}/v1/"
TEMPERATURE = 0.0
WORKERS = 2
PROMPTS = {
    "mt_technical_natural": ("technical-v1", """Translate this Chinese technical search query faithfully into English. Preserve the user's goal, operation, symptoms, environment, constraints, negation, uncertainty, and ambiguity. Use the conventional English terms for technical concepts. Copy commands, flags, paths, filenames, identifiers, APIs, configuration keys, product names, version numbers, and literal error messages as written. If the input paraphrases an error, translate the paraphrase without inventing the exact error text. Do not add a cause, solution, assumption, or constraint. Output only the English translation.

{text}"""),
    "mt_retrieval_natural": ("retrieval-v1", """Rewrite this Chinese technical search query as one concise, natural English query that could find an equivalent English technical question. Keep the original operation or question, symptom, environment, negation, uncertainty, limitations, and ambiguity. Use conventional English technical terms where the equivalence is clear. Keep diagnostic strings and identifiers when present, including commands, flags, paths, product names, versions, and exact error messages. Remove conversational filler only. Do not answer the question, give keyword lists, invent diagnostic details or error strings, or add causes, solutions, assumptions, or constraints. Output only the English query.

{text}"""),
}


def request_hash(base, prompts):
    request = [PROMPT_VERSION, MODEL, base, TEMPERATURE, prompts]
    return hashlib.sha256(json.dumps(request, ensure_ascii=False).encode()).hexdigest()


def verify_baseline(fwd, back, cache):
    forward = unique(read_jsonl(fwd), "query_id")
    plain = unique(read_jsonl(back), "query_id")
    cached = unique(read_jsonl(cache), "query_id")
    if len(forward) != 528 or forward.keys() != plain.keys() or forward.keys() != cached.keys():
        raise ValueError("The three files must contain the same 528 v3 dev queries")
    for qid, query in forward.items():
        row = cached[qid]
        prompts = {dest: BACK_PROMPT.format(text=query[src]) for src, dest in MT_FIELDS.items()}
        if (row["model"] != MODEL or row["prompt_version"] != PROMPT_VERSION
                or row["request_sha256"] != request_hash(BASE_URL, prompts)
                or any(query[src] != plain[qid][src] or row[dest] != plain[qid][dest]
                       for src, dest in MT_FIELDS.items())):
            raise ValueError(f"Plain MT request or result differs from the v3 baseline: {qid}")
    return {qid: row["zh_natural"] for qid, row in forward.items()}, {qid: r["mt_plain_natural"] for qid, r in plain.items()}


def local_model():
    opener = build_opener(ProxyHandler({}))

    def read(path, payload=None):
        request = Request(OLLAMA + path, data=None if payload is None else json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with opener.open(request, timeout=10) as response:
            return json.load(response)

    installed = next((m for m in read("/api/tags")["models"] if m["name"] == MODEL), None)
    if installed is None or installed["digest"].removeprefix("sha256:") != MODEL_DIGEST:
        raise ValueError(f"Local {MODEL} does not match the pinned model artifact")
    details = read("/api/show", {"model": MODEL})
    return {"ollama_version": read("/api/version")["version"], "digest": MODEL_DIGEST,
            "model_parameters": details["parameters"], "model_template": details["template"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fwd", type=Path, default=Path("data/query_variants_v3_fwd.jsonl"))
    parser.add_argument("--plain", type=Path, default=Path("data/query_variants_v3_back.jsonl"))
    parser.add_argument("--baseline-cache", type=Path, default=Path("data/translation_cache_v3/back.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/repro-v3/p2/translation"))
    parser.add_argument("--verify-only", action="store_true", help="Check saved Plain MT without contacting Ollama")
    args = parser.parse_args()
    queries, plain = verify_baseline(args.fwd, args.plain, args.baseline_cache)
    verification = {"split": "dev", "query_field": "zh_natural", "query_count": len(queries),
                    "matching_request_hashes": len(queries), "model": MODEL, "base_url": BASE_URL,
                    "temperature": TEMPERATURE, "baseline_prompt": BACK_PROMPT,
                    "fwd_sha256": file_hash(args.fwd), "plain_sha256": file_hash(args.plain),
                    "baseline_cache_sha256": file_hash(args.baseline_cache),
                    "baseline_digest_recorded_in_v3_cache": False}
    verification_path = args.output / "baseline_verification.json"
    earlier = json.loads(verification_path.read_text(encoding="utf-8")) if verification_path.exists() else {}
    if "plain_controls" not in earlier:
        write_json(verification_path, verification)
    print(f"Verified {len(queries)} Plain MT requests before inference", flush=True)
    if args.verify_only:
        return

    import httpx
    from openai import OpenAI

    model_info = local_model()
    with OpenAI(api_key="ollama", base_url=BASE_URL, http_client=httpx.Client(trust_env=False)) as client:
        controls = earlier.get("plain_controls") if (earlier.get("local_model") == model_info
                   and all(earlier.get(k) == v for k, v in verification.items())) else None
        if controls is None:
            controls = {}
            for qid in sorted(queries)[:3]:
                actual = chat(client, MODEL, BACK_PROMPT.format(text=queries[qid]), TEMPERATURE)
                controls[qid] = {"cached": plain[qid], "replayed": actual, "exact_match": actual == plain[qid]}
        verification.update({"local_model": model_info, "plain_controls": controls, "workers": WORKERS})
        write_json(verification_path, verification)
        print(f"Plain MT control replay: {sum(r['exact_match'] for r in controls.values())}/{len(controls)} exact", flush=True)

        variants = {qid: {"query_id": qid, "zh_natural": text, "mt_plain_natural": plain[qid]}
                    for qid, text in queries.items()}
        for field, (version, template) in PROMPTS.items():
            path = args.output / version
            settings = {"prompt_version": version, "prompt": template, "baseline": verification, "variant_field": field}
            manifest = path / "config.json"
            if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != settings:
                # Control replays are observations; the settings are what make cached requests reusable.
                original = json.loads(manifest.read_text(encoding="utf-8"))
                original["baseline"]["plain_controls"] = controls
                if original != settings:
                    raise ValueError(f"Cached translation settings differ: {manifest}")
            write_json(manifest, settings)
            prompts = {qid: template.format(text=text) for qid, text in queries.items()}

            def translate(prompt):
                result = chat(client, MODEL, prompt, TEMPERATURE)
                if not result:
                    raise ValueError("Empty translation")
                return {field: result}

            scores = run_step(version, prompts, translate, path / "cache.jsonl", WORKERS,
                              model=MODEL, base_url=BASE_URL, temperature=TEMPERATURE)
            if set(scores) != set(queries):
                raise ValueError(f"{version} is incomplete; rerun to resume from its cache")
            write_jsonl(path / "translations.jsonl", ({"query_id": q, "zh_natural": queries[q], field: scores[q][field]} for q in queries))
            for qid, row in variants.items():
                row[field] = scores[qid][field]
        write_jsonl(args.output / "variants.jsonl", variants.values())


if __name__ == "__main__":
    main()
