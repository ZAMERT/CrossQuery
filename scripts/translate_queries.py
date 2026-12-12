"""Generate Chinese query variants and back-translations for the retrieval pipeline.

Step "fwd"  (EN -> ZH, model A): en_orig -> zh_full, zh_mixed
Step "back" (ZH -> EN, model B): zh_full -> mt_plain_full, zh_mixed -> mt_plain_mixed
The proposal requires model B != model A to limit back-translation bias.

Works with any OpenAI-compatible API (OpenAI, DeepSeek, Qwen/DashScope, ...).
Results are cached per query, so the script can be interrupted and re-run.

Example:
  export FWD_API_KEY=...   BACK_API_KEY=...
  python scripts/translate_queries.py --split dev --limit 5 \
      --fwd-model gpt-4o --back-model deepseek-chat \
      --back-base-url https://api.deepseek.com
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROMPT_VERSION = "v3"

FWD_PROMPT = """You are constructing a Chinese-to-English technical
information retrieval benchmark using English Stack Exchange question
titles.

Your task is to generate three Chinese query variants representing
the SAME underlying information need:

- zh_full: a natural, predominantly Chinese technical question.
- zh_mixed: a controlled terminology variant derived from zh_full.
- zh_natural: a realistic query written by a Chinese-speaking user.

Follow the instructions below in order.

## 1. Semantic Fidelity

All three variants MUST preserve the original information need,
including:

- The user's goal, question, or intended operation.
- The problem, symptom, or error being described.
- The relevant software, hardware, and technical environment.
- Version numbers, conditions, limitations, and constraints.
- Negation, uncertainty, and logical relationships.

Do not answer the question.
Do not introduce new assumptions, causes, solutions, or constraints.
Do not omit information that could affect retrieval relevance.

If the original title is ambiguous or grammatically incomplete,
preserve its most defensible meaning without inventing missing context.

## 2. Classify Source Expressions

Distinguish between the following three categories before generating
the queries.

### Category A: Protected Technical Identifiers

These include:

- Commands and command-line flags.
- File paths, filenames, and file extensions.
- Code identifiers, API names, and configuration keys.
- Exact error messages and exception names.
- Software, product, and platform identifiers.
- Version numbers and hardware model numbers.

Preserve their exact forms in zh_full and zh_mixed whenever their
literal identity is important to the question.

For software and product names with widely accepted Chinese names,
either the original name or the conventional Chinese name may be used,
but the choice must remain consistent between zh_full and zh_mixed.

Do not translate code identifiers or invent alternative error messages.

Quotation marks alone do not make a phrase a protected identifier.
Distinguish exact system messages from ordinary quoted descriptions.

### Category B: Flexible Technical Terminology

These are technical concepts that have both understandable Chinese
translations and commonly used English expressions.

Examples include:

- bug / 缺陷
- cache / 缓存
- source code / 源代码
- custom ROM / 自定义 ROM
- symbolic link / 符号链接
- SMS / 短信
- API request / API 请求

Whether an English term should be retained depends on the technical
context and realistic Chinese language usage.

Do not assume that every technical concept should remain in English.

### Category C: Ordinary Natural Language

These include general words and phrases that do not carry a specific
technical identity in the given context.

Examples include:

- last read page
- looking for
- mobile phone calls
- additional languages

Translate these naturally into Chinese.

Do not retain ordinary English words or phrases merely to increase
the amount of English in a mixed-language query.

The categories depend on context. The examples are illustrative,
not exhaustive.

## 3. Generate zh_full

First, generate a faithful and natural Chinese translation.

Requirements:

- Use standard Chinese translations for technical concepts when
  appropriate.
- Preserve protected technical identifiers.
- Use conventional English abbreviations and technical names when
  translating them would be unnatural or ambiguous.
- Prefer expressions that a Chinese-speaking technical user
  can readily understand.
- Do not force the translation to contain only Chinese characters.

zh_full is the reference sentence for constructing zh_mixed.

## 4. Generate zh_mixed FROM zh_full

Construct zh_mixed by selectively replacing suitable Chinese
technical terms in zh_full with their English equivalents.

Requirements:

- Keep the sentence structure, word order, and meaning of zh_full.
- Keep all protected identifiers consistent with zh_full.
- Preserve English terms only when Chinese-speaking technical users
  would plausibly use those terms in Chinese communication.
- Prefer established technical jargon, abbreviations, and
  domain-specific expressions.
- Do not replace ordinary Chinese words with English merely to
  create a difference.
- Do not independently rewrite or retranslate the entire sentence.
- Do not change the goal, symptoms, conditions, or constraints.
- Make only minimal grammatical adjustments when required.

IMPORTANT:

zh_mixed is a controlled terminology variant, not a separate
translation of the English title.

If no meaningful and natural terminology replacement is available,
zh_mixed MUST be identical to zh_full.

Do not force a difference.
There is no required minimum number or percentage of English words.

## 5. Generate zh_natural INDEPENDENTLY

Imagine that a Chinese-speaking developer or technical user is
experiencing the same problem and wants to find relevant technical
information online.

Write the query as that user might naturally express it.

Unlike zh_full and zh_mixed, zh_natural may:

- Change sentence structure and word order.
- Use colloquial expressions.
- Use common abbreviations and conventional Chinese product names.
- Naturally mix Chinese and English technical terminology.
- Remove redundant conversational framing.
- Use either a natural question or a concise search-style query.
- Describe an error in Chinese when appropriate, provided that its
  meaning and necessary diagnostic information are preserved.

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
4. Are the differences between zh_full and zh_mixed limited to
   terminology replacements and minimal grammatical adjustments?
5. Does zh_mixed avoid unnecessary English words and phrases?
6. Does zh_natural resemble a plausible Chinese user query?
7. Has any variant introduced information absent from the original?
8. Are all three variants written primarily in Chinese, except when
   exact technical strings must remain in English?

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


# Literal technical strings that must survive translation (for the QA report only).
LITERAL = re.compile(r"[\w./\\-]*\d[\w./\\-]*|[\w-]*[_/\\.][\w./\\-]+|--?[A-Za-z][\w-]*|`[^`]+`|\"[^\"]+\"")


def literals(text):
    return sorted({m.group(0).strip("`.,?\"") for m in LITERAL.finditer(text) if len(m.group(0).strip("`.,?\"")) > 1})


def make_client(base_url, key_env):
    from openai import OpenAI
    key = os.environ.get(key_env)
    if not key:
        sys.exit(f"Set the {key_env} environment variable")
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


def chat(client, model, prompt, temperature, retries=8):
    for attempt in range(retries):
        try:
            THROTTLE.wait()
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
        m = re.search(r'"zh_full"\s*:\s*"(.*?)"\s*,\s*"zh_mixed"\s*:\s*"(.*)"\s*}', text, flags=re.S)
        if not m:
            raise
        obj, repaired = {"zh_full": m.group(1), "zh_mixed": m.group(2)}, True
    out = {k: obj[k].strip() for k in ("zh_full", "zh_mixed")}
    if not all(out.values()):
        raise ValueError("empty translation")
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


def run_step(name, todo, work, cache_path, workers):
    lock = threading.Lock()
    done = failed = 0
    with cache_path.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(work, q): q["query_id"] for q in todo}
        for fut in as_completed(futures):
            qid = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:
                failed += 1
                print(f"[{name}] FAILED {qid}: {exc}", file=sys.stderr)
                continue
            with lock:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
            done += 1
            if done % 25 == 0:
                print(f"[{name}] {done}/{len(todo)}")
    print(f"[{name}] finished: {done} ok, {failed} failed (re-run to retry failures)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queries", default="data/cqadupstack/queries.jsonl")
    p.add_argument("--output", default="data/query_variants.jsonl")
    p.add_argument("--cache-dir", default="data/translation_cache")
    p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p.add_argument("--limit", type=int, help="only the first N queries (for a trial run)")
    p.add_argument("--fwd-model", required=True)
    p.add_argument("--fwd-base-url")
    p.add_argument("--fwd-key-env", default="FWD_API_KEY")
    p.add_argument("--back-model", required=True)
    p.add_argument("--back-base-url")
    p.add_argument("--back-key-env", default="BACK_API_KEY")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--rpm", type=float, default=0, help="max requests per minute (0 = no limit)")
    args = p.parse_args()
    global THROTTLE
    THROTTLE = Throttle(args.rpm)
    if args.fwd_model == args.back_model and args.fwd_base_url == args.back_base_url:
        sys.exit("Use a different model for ZH->EN than for EN->ZH (proposal §5.3)")

    queries = [json.loads(l) for l in Path(args.queries).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.split != "all":
        queries = [q for q in queries if q["split"] == args.split]
    queries.sort(key=lambda q: q["query_id"])
    if args.limit:
        queries = queries[:args.limit]
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fwd_path, back_path = cache_dir / "fwd.jsonl", cache_dir / "back.jsonl"

    # Step 1: EN -> ZH
    fwd_client = make_client(args.fwd_base_url, args.fwd_key_env)
    fwd_cache = load_cache(fwd_path)

    def fwd_work(q):
        raw = chat(fwd_client, args.fwd_model, FWD_PROMPT.format(title=q["en_orig"]), args.temperature)
        return {"query_id": q["query_id"], **parse_fwd(raw), "model": args.fwd_model,
                "prompt_version": PROMPT_VERSION}

    run_step("en->zh", [q for q in queries if q["query_id"] not in fwd_cache], fwd_work, fwd_path, args.workers)
    fwd_cache = load_cache(fwd_path)

    # Step 2: ZH -> EN (plain MT, never sees the English original)
    back_client = make_client(args.back_base_url, args.back_key_env)
    back_cache = load_cache(back_path)

    def back_work(q):
        zh = fwd_cache[q["query_id"]]
        return {"query_id": q["query_id"],
                "mt_plain_full": chat(back_client, args.back_model, BACK_PROMPT.format(text=zh["zh_full"]), args.temperature),
                "mt_plain_mixed": chat(back_client, args.back_model, BACK_PROMPT.format(text=zh["zh_mixed"]), args.temperature),
                "model": args.back_model, "prompt_version": PROMPT_VERSION}

    run_step("zh->en", [q for q in queries if q["query_id"] in fwd_cache and q["query_id"] not in back_cache],
             back_work, back_path, args.workers)
    back_cache = load_cache(back_path)

    # Assemble the variants file and a QA report
    variants, report = [], []
    for q in queries:
        qid = q["query_id"]
        if qid not in fwd_cache or qid not in back_cache:
            continue
        f, b = fwd_cache[qid], back_cache[qid]
        variants.append({"query_id": qid, "zh_full": f["zh_full"], "zh_mixed": f["zh_mixed"],
                         "mt_plain_full": b["mt_plain_full"], "mt_plain_mixed": b["mt_plain_mixed"]})
        lits = literals(q["en_orig"])
        missing = sorted({l for l in lits for v in ("zh_full", "zh_mixed") if l.lower() not in f[v].lower()})
        report.append({"query_id": qid, "en_orig": q["en_orig"], **variants[-1], "missing_literals": missing})
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in variants), encoding="utf-8")
    report_path = out.with_name(out.stem + "_report.jsonl")
    report_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in report), encoding="utf-8")
    flagged = sum(bool(r["missing_literals"]) for r in report)
    same = sum(r["zh_full"] == r["zh_mixed"] for r in report)
    print(f"Wrote {len(variants)}/{len(queries)} variants to {out}")
    print(f"QA report: {report_path} ({flagged} queries with possibly altered literals, "
          f"{same} with zh_mixed identical to zh_full)")
    if len(variants) < len(queries):
        print("Some queries are missing; re-run the same command to retry them.")


if __name__ == "__main__":
    main()