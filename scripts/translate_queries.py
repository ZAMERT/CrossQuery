"""Generate Chinese query variants and back-translations for the retrieval pipeline.

Step "fwd"  (EN -> ZH, model A): en_orig -> zh_full, zh_mixed, zh_natural
Step "back" (ZH -> EN, model B): each Chinese variant -> its mt_plain_* variant
The proposal requires model B != model A to limit back-translation bias.

Works with OpenAI-compatible Chat Completions and Portkey's Responses API.
Results are cached per query, so the script can be interrupted and re-run.

Example:
  export FWD_API_KEY=...   BACK_API_KEY=...
  python scripts/translate_queries.py --split dev --limit 5 \
      --fwd-model gpt-4o --back-model deepseek-chat \
      --back-base-url https://api.deepseek.com
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROMPT_VERSION = "v3"
ZH_FIELDS = ("zh_full", "zh_mixed", "zh_natural")
MT_FIELDS = {field: field.replace("zh_", "mt_plain_", 1) for field in ZH_FIELDS}

FWD_PROMPT = """You are constructing a Chinese-to-English technical information retrieval benchmark using English Stack Exchange question titles.

Your task is to generate three Chinese query variants representing the SAME underlying information need:

- zh_full: a natural, predominantly Chinese technical question.
- zh_mixed: a controlled terminology variant derived from zh_full.
- zh_natural: a realistic query written by a Chinese-speaking user.

Follow the instructions below in order.

## 1. Semantic Fidelity

All three variants MUST preserve the original information need, including:

- The user's goal, question, or intended operation.
- The problem, symptom, or error being described.
- The relevant software, hardware, and technical environment.
- Version numbers, conditions, limitations, and constraints.
- Negation, uncertainty, and logical relationships.

Do not answer the question.
Do not introduce new assumptions, causes, solutions, or constraints.
Do not omit information that could affect retrieval relevance.

If the original title is ambiguous or grammatically incomplete, preserve its most defensible meaning without inventing missing context.

## 2. Classify Source Expressions

Distinguish between the following three categories before generating the queries.

### Category A: Protected Technical Identifiers

These include:

- Commands and command-line flags.
- File paths, filenames, and file extensions.
- Code identifiers, API names, and configuration keys.
- Exact error messages and exception names.
- Software, product, and platform identifiers.
- Version numbers and hardware model numbers.

Preserve their exact forms in zh_full and zh_mixed whenever their literal identity is important to the question.

For software and product names with widely accepted Chinese names, either the original name or the conventional Chinese name may be used, but the choice must remain consistent between zh_full and zh_mixed.

Do not translate code identifiers or invent alternative error messages.

Quotation marks alone do not make a phrase a protected identifier. Distinguish exact system messages from ordinary quoted descriptions.

### Category B: Flexible Technical Terminology

These are technical concepts that have both understandable Chinese translations and commonly used English expressions.

Examples include:

- bug / 缺陷
- cache / 缓存
- source code / 源代码
- custom ROM / 自定义 ROM
- symbolic link / 符号链接
- SMS / 短信
- API request / API 请求

Whether an English term should be retained depends on the technical context and realistic Chinese language usage.

Do not assume that every technical concept should remain in English.

### Category C: Ordinary Natural Language

These include general words and phrases that do not carry a specific technical identity in the given context.

Examples include:

- last read page
- looking for
- mobile phone calls
- additional languages

Translate these naturally into Chinese.

Do not retain ordinary English words or phrases merely to increase the amount of English in a mixed-language query.

The categories depend on context. The examples are illustrative, not exhaustive.

## 3. Generate zh_full

First, generate a faithful and natural Chinese translation.

Requirements:

- Use standard Chinese translations for technical concepts when appropriate.
- Preserve protected technical identifiers.
- Use conventional English abbreviations and technical names when translating them would be unnatural or ambiguous.
- Prefer expressions that a Chinese-speaking technical user can readily understand.
- Do not force the translation to contain only Chinese characters.

zh_full is the reference sentence for constructing zh_mixed.

## 4. Generate zh_mixed FROM zh_full

Construct zh_mixed by selectively replacing suitable Chinese technical terms in zh_full with their English equivalents.

Requirements:

- Keep the sentence structure, word order, and meaning of zh_full.
- Keep all protected identifiers consistent with zh_full.
- Preserve English terms only when Chinese-speaking technical users would plausibly use those terms in Chinese communication.
- Prefer established technical jargon, abbreviations, and domain-specific expressions.
- Do not replace ordinary Chinese words with English merely to create a difference.
- Do not independently rewrite or retranslate the entire sentence.
- Do not change the goal, symptoms, conditions, or constraints.
- Make only minimal grammatical adjustments when required.

IMPORTANT:

zh_mixed is a controlled terminology variant, not a separate translation of the English title.

If no meaningful and natural terminology replacement is available, zh_mixed MUST be identical to zh_full.

Do not force a difference.
There is no required minimum number or percentage of English words.

## 5. Generate zh_natural INDEPENDENTLY

Imagine that a Chinese-speaking developer or technical user is experiencing the same problem and wants to find relevant technical information online.

Write the query as that user might naturally express it.

Unlike zh_full and zh_mixed, zh_natural may:

- Change sentence structure and word order.
- Use colloquial expressions.
- Use common abbreviations and conventional Chinese product names.
- Naturally mix Chinese and English technical terminology.
- Remove redundant conversational framing.
- Use either a natural question or a concise search-style query.
- Describe an error in Chinese when appropriate, provided that its meaning and necessary diagnostic information are preserved.

However, zh_natural must NOT:

- Introduce new technical details.
- Invent causes, symptoms, or solutions.
- Remove meaningful conditions or constraints.
- Change the original information need.
- Become unnecessarily vague or overly keyword-stuffed.

Do not force zh_natural to differ from the other two variants.
Naturalness is more important than artificial diversity.

## 6. Validate the Three Variants

Before returning the output, silently check:

1. Do all three variants express the same information need?
2. Are all important technical details preserved?
3. Are protected identifiers consistent between zh_full and zh_mixed?
4. Are the differences between zh_full and zh_mixed limited to terminology replacements and minimal grammatical adjustments?
5. Does zh_mixed avoid unnecessary English words and phrases?
6. Does zh_natural resemble a plausible Chinese user query?
7. Has any variant introduced information absent from the original?
8. Are all three variants written primarily in Chinese, except when exact technical strings must remain in English?

If any check fails, revise the affected variant before returning it.

## 7. Examples

Example 1:

English:
Do I have to install a custom ROM if I root?

Output:
{{
  "zh_full": "获取 root 权限后，是否必须安装自定义 ROM？",
  "zh_mixed": "获取 root 权限后，是否必须安装 custom ROM？",
  "zh_natural": "手机 root 之后一定要刷第三方 ROM 吗？"
}}

Example 2:

English:
Good free pdf reader for android that opens the last read page

Output:
{{
  "zh_full": "有没有能记住上次阅读位置的免费 Android PDF 阅读器？",
  "zh_mixed": "有没有能记住上次阅读位置的免费 Android PDF 阅读器？",
  "zh_natural": "安卓上有没有免费的 PDF 阅读器，下次打开能接着上次的位置看？"
}}

Example 3:

English:
Always shows "Local calendar cannot sync with Google calendar. You need a google account."

Output:
{{
  "zh_full": "总是显示报错：Local calendar cannot sync with Google calendar. You need a google account.",
  "zh_mixed": "总是显示报错：Local calendar cannot sync with Google calendar. You need a google account.",
  "zh_natural": "本地日历一直无法同步到 Google 日历，提示需要 Google 账户。"
}}

Example 4:

English:
Can I change the dalvik cache location e.g. with a symbolic link?

Output:
{{
  "zh_full": "可以更改 dalvik 缓存的位置吗，例如使用符号链接？",
  "zh_mixed": "可以更改 dalvik cache 的位置吗，例如使用符号链接？",
  "zh_natural": "dalvik cache 能换个存放位置吗？比如用软链接。"
}}

Example 5:

English:
What is SNS App?

Output:
{{
  "zh_full": "SNS 应用是什么？",
  "zh_mixed": "SNS App 是什么？",
  "zh_natural": "SNS App 是干什么的？"
}}

## 8. Output Format

Return ONLY a valid JSON object with exactly these three keys:

{{
  "zh_full": "...",
  "zh_mixed": "...",
  "zh_natural": "..."
}}

Do not include explanations, reasoning, markdown, or additional keys.
Escape quotation marks correctly inside JSON strings.

English question title:
{title}
"""

BACK_PROMPT = """Translate the following Chinese question into English. Output only the translation.

{text}"""

# Possible literals in full and mixed translations, for manual QA only.
LITERAL = re.compile(r"[\w./\\-]*\d[\w./\\-]*|[\w-]*[_/\\.][\w./\\-]+|--?[A-Za-z][\w-]*|`[^`]+`|\"[^\"]+\"")


def literals(text):
    return sorted({m.group(0).strip("`.,?\"") for m in LITERAL.finditer(text) if len(m.group(0).strip("`.,?\"")) > 1})


def make_client(base_url, key_env, *, provider="chat"):
    from openai import OpenAI
    key = os.environ.get(key_env)
    if not key:
        sys.exit(f"Set the {key_env} environment variable")
    if provider == "portkey":
        return OpenAI(api_key="unused", base_url=base_url or "https://api.portkey.ai/v1",
                      default_headers={"x-portkey-api-key": key})
    return OpenAI(api_key=key, base_url=base_url)


class Throttle:
    """Keep at most `rpm` requests per minute across all worker threads."""
    def __init__(self, rpm):
        self.interval = 60.0 / rpm if rpm else 0
        self.lock = threading.Lock()
        self.next_time = 0.0

    def wait(self):
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_time)
            self.next_time = start + self.interval
        time.sleep(max(0.0, start - now))


THROTTLE = Throttle(0)


def clean_output(text):
    # Reasoning models (e.g. Qwen3) may prepend <think>...</think>.
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def chat(client, model, prompt, temperature, retries=8, *, provider="chat"):
    for attempt in range(retries):
        try:
            THROTTLE.wait()
            if provider == "portkey":
                response = client.responses.create(model=model, input=prompt)
                return clean_output(response.output_text)
            resp = client.chat.completions.create(
                model=model, temperature=temperature,
                messages=[{"role": "user", "content": prompt}])
            return clean_output(resp.choices[0].message.content)
        except Exception as exc:  # rate limits, timeouts
            if attempt == retries - 1:
                raise
            wait = min(2 ** attempt, 60)
            print(f"  retry in {wait}s: {exc}", file=sys.stderr)
            time.sleep(wait)


def parse_fwd(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    repaired = False
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        # Common failure: unescaped quotation marks inside a value.
        match = re.fullmatch(
            r'\{\s*"zh_full"\s*:\s*"(.*?)"\s*,\s*"zh_mixed"\s*:\s*"(.*?)"\s*,'
            r'\s*"zh_natural"\s*:\s*"(.*?)"\s*\}', text, flags=re.S,
        )
        if not match:
            raise
        obj = dict(zip(ZH_FIELDS, match.groups()))
        repaired = True
    if not isinstance(obj, dict) or set(obj) != set(ZH_FIELDS):
        raise ValueError("expected exactly zh_full, zh_mixed, and zh_natural")
    for field in ZH_FIELDS:
        if not isinstance(obj[field], str) or not obj[field].strip():
            raise ValueError(f"missing or empty translation: {field}")
    out = {field: obj[field].strip() for field in ZH_FIELDS}
    if repaired:
        out["json_repaired"] = True
    return out


def load_cache(path):
    cache = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cache[row["query_id"]] = row
    return cache


def run_step(name, prompts, work, cache_path, workers, *, model, base_url, temperature, provider="chat"):
    settings = [PROMPT_VERSION, model, base_url, temperature if provider == "chat" else None]
    if provider != "chat":
        settings.append(provider)
    request_hashes = {
        qid: hashlib.sha256(json.dumps([*settings, prompt],
                                       ensure_ascii=False).encode("utf-8")).hexdigest()
        for qid, prompt in prompts.items()
    }
    results = {qid: row for qid, row in load_cache(cache_path).items()
               if qid in request_hashes and row.get("request_sha256") == request_hashes[qid]}
    done = failed = 0
    todo = {qid: prompt for qid, prompt in prompts.items() if qid not in results}
    with cache_path.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(work, prompt): qid for qid, prompt in todo.items()}
        for fut in as_completed(futures):
            qid = futures[fut]
            try:
                fields = fut.result()
            except Exception as exc:
                failed += 1
                print(f"[{name}] FAILED {qid}: {exc}", file=sys.stderr)
                continue
            row = {"query_id": qid, **fields, "model": model, "prompt_version": PROMPT_VERSION,
                   "request_sha256": request_hashes[qid]}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            results[qid] = row
            done += 1
            if done % 25 == 0:
                print(f"[{name}] {done}/{len(todo)}")
    print(f"[{name}] finished: {done} ok, {failed} failed (re-run to retry failures)")
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["both", "fwd", "back"], default="both")
    p.add_argument("--queries", default="data/cqadupstack/queries.jsonl")
    p.add_argument("--fwd-input", type=Path, help="FWD output JSONL to read in --stage back")
    p.add_argument("--output", help="output JSONL (default includes prompt version, split, and trial limit)")
    p.add_argument("--cache-dir", default=f"data/translation_cache_{PROMPT_VERSION}")
    p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p.add_argument("--limit", type=int, help="only the first N queries (for a trial run)")
    p.add_argument("--fwd-model")
    p.add_argument("--fwd-provider", choices=["chat", "portkey"], default="chat")
    p.add_argument("--fwd-base-url")
    p.add_argument("--fwd-key-env")
    p.add_argument("--back-model")
    p.add_argument("--back-provider", choices=["chat", "portkey"], default="chat")
    p.add_argument("--back-base-url")
    p.add_argument("--back-key-env")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--rpm", type=float, default=0, help="max requests per minute (0 = no limit)")
    args = p.parse_args()
    global THROTTLE
    THROTTLE = Throttle(args.rpm)
    if args.stage != "back" and not args.fwd_model:
        p.error("--fwd-model is required for FWD")
    if args.stage != "fwd" and not args.back_model:
        p.error("--back-model is required for BACK")
    if args.stage == "back" and (args.fwd_input is None or not args.fwd_input.is_file()):
        p.error("--stage back requires an existing --fwd-input JSONL file")
    if args.stage != "back" and args.fwd_input is not None:
        p.error("--fwd-input is only used with --stage back")
    if args.stage == "both" and (args.fwd_model == args.back_model
                                 and args.fwd_provider == args.back_provider
                                 and args.fwd_base_url == args.back_base_url):
        p.error("use a different model for ZH->EN than for EN->ZH (proposal §5.3)")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")

    queries = [json.loads(l) for l in Path(args.queries).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.stage == "back":
        forward_rows = load_cache(args.fwd_input)
        unknown_ids = forward_rows.keys() - {q["query_id"] for q in queries}
        if unknown_ids:
            p.error(f"--fwd-input contains an unknown query ID: {min(unknown_ids)}")
        queries = [q for q in queries if q["query_id"] in forward_rows]
    if args.split != "all":
        queries = [q for q in queries if q["split"] == args.split]
    queries.sort(key=lambda q: q["query_id"])
    if args.limit:
        queries = queries[:args.limit]
    if not queries:
        p.error("no queries selected")
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fwd_path, back_path = cache_dir / "fwd.jsonl", cache_dir / "back.jsonl"

    if args.stage == "back":
        fwd_cache = {q["query_id"]: forward_rows[q["query_id"]] for q in queries}
        for qid, row in fwd_cache.items():
            if any(not isinstance(row.get(field), str) or not row[field].strip() for field in ZH_FIELDS):
                p.error(f"--fwd-input requires three nonempty Chinese variants for {qid}")
            if row.get("fwd_model") == args.back_model:
                p.error("use a different model for ZH->EN than for EN->ZH (proposal §5.3)")
    else:
        fwd_key_env = args.fwd_key_env or ("PORTKEY_API_KEY" if args.fwd_provider == "portkey" else "FWD_API_KEY")
        fwd_client = make_client(args.fwd_base_url, fwd_key_env, provider=args.fwd_provider)
        fwd_prompts = {q["query_id"]: FWD_PROMPT.format(title=q["en_orig"]) for q in queries}

        def fwd_work(prompt):
            raw = chat(fwd_client, args.fwd_model, prompt, args.temperature, provider=args.fwd_provider)
            return parse_fwd(raw)

        fwd_cache = run_step("en->zh", fwd_prompts, fwd_work, fwd_path, args.workers,
                             model=args.fwd_model, base_url=str(fwd_client.base_url), temperature=args.temperature,
                             provider=args.fwd_provider)

    # Step 2: ZH -> EN (plain MT, never sees the English original)
    if args.stage != "fwd":
        back_key_env = args.back_key_env or ("PORTKEY_API_KEY" if args.back_provider == "portkey" else "BACK_API_KEY")
        back_client = make_client(args.back_base_url, back_key_env, provider=args.back_provider)
        back_prompts = {qid: {dest: BACK_PROMPT.format(text=row[src]) for src, dest in MT_FIELDS.items()}
                        for qid, row in fwd_cache.items()}

        def back_work(prompts):
            translations = {field: chat(back_client, args.back_model, prompt, args.temperature,
                                        provider=args.back_provider) for field, prompt in prompts.items()}
            if not all(translations.values()):
                raise ValueError("empty back-translation")
            return translations

        back_cache = run_step("zh->en", back_prompts, back_work, back_path, args.workers,
                              model=args.back_model, base_url=str(back_client.base_url), temperature=args.temperature,
                              provider=args.back_provider)

    # Assemble the variants file and a QA report
    variants, report = [], []
    for q in queries:
        qid = q["query_id"]
        if qid not in fwd_cache or (args.stage != "fwd" and qid not in back_cache):
            continue
        f = fwd_cache[qid]
        variant = {"query_id": qid, **{field: f[field] for field in ZH_FIELDS}}
        if args.stage == "fwd":
            variant["fwd_model"] = args.fwd_model
        else:
            variant.update({field: back_cache[qid][field] for field in MT_FIELDS.values()})
        variants.append(variant)
        lits = literals(q["en_orig"])
        # zh_natural may paraphrase an error while retaining its diagnostic meaning.
        missing = sorted({l for l in lits for v in ("zh_full", "zh_mixed") if l.lower() not in f[v].lower()})
        report.append({"query_id": qid, "en_orig": q["en_orig"], **variants[-1], "missing_literals": missing})
    if len(variants) < len(queries):
        sys.exit(f"Completed {len(variants)}/{len(queries)} variants. Re-run the same command to retry missing queries; "
                 "successful results are cached.")
    suffix = "" if args.split == "dev" else f"_{args.split}"
    if args.stage != "both":
        suffix += f"_{args.stage}"
    if args.limit is not None:
        suffix += f"_limit{args.limit}"
    out = Path(args.output or f"data/query_variants_{PROMPT_VERSION}{suffix}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in variants), encoding="utf-8")
    report_path = out.with_name(out.stem + "_report.jsonl")
    report_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in report), encoding="utf-8")
    flagged = sum(bool(r["missing_literals"]) for r in report)
    same = sum(r["zh_full"] == r["zh_mixed"] for r in report)
    print(f"Wrote {len(variants)}/{len(queries)} variants to {out}")
    print(f"QA report: {report_path} ({flagged} queries with possibly altered literals, "
          f"{same} with zh_mixed identical to zh_full)")


if __name__ == "__main__":
    main()
