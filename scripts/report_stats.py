"""Statistics for the final report, read from the saved test runs (no retrieval, CPU only).

1. Significance: a fixed family of paired comparisons on per-query nDCG@10, two-sided paired
   randomization (sign-flip) tests, Holm correction over the whole family.
2. RQ3: nDCG@10 for queries with and without code-like literals in the Chinese query, and a
   top-10 success breakdown against the English reference (translated vs English query).
3. Per-forum nDCG@10 of the main systems.

Writes reports/final/significance.{md,tex}, rq3.md and forums.md.

PYTHONPATH=src:scripts python scripts/report_stats.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

RUNS = Path("runs/experiments/v3/bge-m3-2048/test")
VARIANTS = Path("data/query_variants_v3_test_back.jsonl")
OUT = Path("reports/final")
VERSIONS = ("natural", "full", "mixed")
TRIALS = 20000

# Fixed comparison family: (group, label, (version_a, system_a), (version_b, system_b), restrict)
# "restrict" keeps only queries whose zh_full and zh_mixed differ (identical inputs give a zero difference).
FAMILY = []
for v in VERSIONS:
    FAMILY.append(("RQ1", f"Translated vs direct dense ({v})", (v, "dense-translated"), (v, "dense-direct"), False))
for s in ("dense-direct", "dense-translated", "translate-bm25"):
    FAMILY.append(("RQ2", f"Mixed vs full: {s}", ("mixed", s), ("full", s), True))
for v in VERSIONS:
    FAMILY.append(("Hybrid", f"Tuned hybrid vs direct dense ({v})", (v, "hybrid-rrf-tuned"), (v, "dense-direct"), False))
    FAMILY.append(("Hybrid", f"Tuned hybrid vs translated dense ({v})", (v, "hybrid-rrf-tuned"), (v, "dense-translated"), False))
for v in VERSIONS:
    FAMILY.append(("Rerank", f"Chinese CE fusion vs translated dense ({v})", (v, "rerank-chinese"), (v, "dense-translated"), False))
for v in VERSIONS:
    for p in ("crossquery-fast", "crossquery-balanced", "crossquery-quality"):
        FAMILY.append(("Presets", f"{p} vs Chinese CE fusion ({v})", (v, p), (v, "rerank-chinese"), False))
for v in VERSIONS:
    FAMILY.append(("English gap", f"Translated dense vs English dense ({v})", (v, "dense-translated"), ("english", "dense-english"), False))
    FAMILY.append(("English gap", f"Chinese CE fusion vs English CE fusion ({v})", (v, "rerank-chinese"), ("english", "rerank-english"), False))

LITERAL = [re.compile(p) for p in (
    r"(?<![\w-])--?[A-Za-z][\w-]*", r"(?<![\w.])(?:~|\.\.?)?/[\w.\-]+(?:/[\w.\-]+)*",
    r"(?<![\w.])(?:\w+)?\.(?:[A-Za-z]\w*)(?![\w.])", r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b", r"`[^`]+`",
    r'[“"「][^”"」]*[A-Za-z]{2,}[^”"」]*[”"」]', r"[A-Za-z][\w'’,.:-]*(?:\s+[A-Za-z][\w'’,.:-]*){4,}")]


def load(version, system):
    path = RUNS / version / system / "per_query.jsonl"
    if not path.exists():
        return None
    return {r["query_id"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


def metrics(version, system):
    path = RUNS / version / system / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def sign_flip(a, b):
    d = np.asarray(a) - np.asarray(b)
    signs = np.random.default_rng(650).choice((-1.0, 1.0), size=(TRIALS, len(d)))
    hits = (np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12).sum()
    return float(d.mean()), float((hits + 1) / (TRIALS + 1))


def holm(pvalues):
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    variants = {v["query_id"]: v for v in map(json.loads, VARIANTS.read_text().splitlines()) if v}
    differ = {q for q, v in variants.items() if v["zh_full"] != v["zh_mixed"]}

    # ---- 1. Significance ----
    rows, missing = [], []
    for group, label, a, b, restrict in FAMILY:
        ra, rb = load(*a), load(*b)
        if ra is None or rb is None:
            missing.append(label)
            continue
        ids = sorted(set(ra) & set(rb))
        if restrict:
            ids = [q for q in ids if q in differ]
        d, p = sign_flip([ra[q]["nDCG@10"] for q in ids], [rb[q]["nDCG@10"] for q in ids])
        rows.append({"group": group, "label": label, "n": len(ids), "delta": d, "p": p})
    adj = holm(np.array([r["p"] for r in rows]))
    for r, pa in zip(rows, adj):
        r["p_holm"] = float(pa)
    md = [f"# Significance on test (per-query nDCG@10, {TRIALS} sign flips, Holm over {len(rows)} tests)", ""]
    if missing:
        md += [f"Missing runs, left out of the family: {', '.join(missing)}", ""]
    md += ["| Group | Comparison (A vs B) | Queries | Δ (A−B) | p | p (Holm) |", "|---|---|---:|---:|---:|---:|"]
    tex = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule", r"Comparison (A vs.\ B) & Queries & $\Delta$ & $p$ & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    last = None
    for r in rows:
        md.append(f"| {r['group']} | {r['label']} | {r['n']} | {r['delta']:+.4f} | {r['p']:.4f} | {r['p_holm']:.4f} |")
        if last is not None and r["group"] != last:
            tex.append(r"\midrule")
        last = r["group"]
        fmt = lambda x: "$<$0.001" if x < 0.001 else f"{x:.3f}"
        tex.append(f"{r['label']} & {r['n']} & {r['delta']:+.3f} & {fmt(r['p'])} & {fmt(r['p_holm'])} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "significance.md").write_text("\n".join(md) + "\n")
    (OUT / "significance.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))

    # ---- 2. RQ3 ----
    md = ["", "# RQ3", ""]
    for v in VERSIONS:
        runs = {s: load(v, s) for s in ("translate-bm25", "dense-direct", "dense-translated", "rerank-chinese")}
        runs["dense-english"] = load("english", "dense-english")
        runs["rerank-english"] = load("english", "rerank-english")
        if any(r is None for r in runs.values()):
            md += [f"## {v}: missing runs", ""]
            continue
        ids = sorted(runs["dense-translated"])
        lit = {q for q in ids if any(p.search(variants[q][f"zh_{v}"]) for p in LITERAL)}
        md += [f"## {v}", "", f"Code-like literal in zh_{v}: {len(lit)}/{len(ids)} queries.", "",
               "| System | literal | other |", "|---|---:|---:|"]
        for s, r in runs.items():
            a = np.mean([r[q]["nDCG@10"] for q in lit]) if lit else float("nan")
            b = np.mean([r[q]["nDCG@10"] for q in ids if q not in lit])
            md.append(f"| {s} | {a:.4f} | {b:.4f} |")
        for zh, en in (("dense-translated", "dense-english"), ("rerank-chinese", "rerank-english")):
            hit = lambda r, q: r[q]["MRR@10"] > 0      # a relevant post in the top 10
            both = sum(hit(runs[zh], q) and hit(runs[en], q) for q in ids)
            en_only = sum(not hit(runs[zh], q) and hit(runs[en], q) for q in ids)
            zh_only = sum(hit(runs[zh], q) and not hit(runs[en], q) for q in ids)
            none = len(ids) - both - en_only - zh_only
            md += ["", f"Top-10 success, {zh} ({v}) vs {en}: both {both}, English only {en_only}, "
                   f"Chinese only {zh_only}, neither {none} (of {len(ids)})."]
        md.append("")
    (OUT / "rq3.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # ---- 3. Per forum ----
    md = ["# Per-forum nDCG@10 (test)", "", "| Version | System | android | programmers | unix |", "|---|---|---:|---:|---:|"]
    for v, s in [(v, s) for v in VERSIONS for s in ("translate-bm25", "dense-direct", "dense-translated", "rerank-chinese")] + \
                [("english", s) for s in ("bm25-english", "dense-english", "rerank-english")]:
        m = metrics(v, s)
        if m:
            pf = m["per_forum"]
            md.append(f"| {v} | {s} | " + " | ".join(f"{pf[f]['nDCG@10']:.4f}" for f in ("android", "programmers", "unix")) + " |")
    (OUT / "forums.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if missing:
        print(f"\nWARNING: {len(missing)} comparisons skipped because runs are missing (natural?). "
              "Re-run when they are available so the Holm family is complete.", file=sys.stderr)


def overlap_analysis():
    """Word overlap between each back-translation and the original English title, and whether the
    translated-dense advantage grows with overlap (a sign of back-translation bias)."""
    report = Path("data/query_variants_v3_test_back_report.jsonl")
    rows = {r["query_id"]: r for r in map(json.loads, report.read_text().splitlines()) if r}
    tok = lambda s: set(re.findall(r"[a-z0-9]+", s.lower()))
    md = ["# Back-translation overlap with the original English title (test)", "",
          "| Version | Mean word Jaccard | Exact match | Δ translated−direct, low / mid / high overlap third |",
          "|---|---:|---:|---|"]
    for v in VERSIONS:
        jac = {q: len(tok(r[f"mt_plain_{v}"]) & tok(r["en_orig"])) / max(1, len(tok(r[f"mt_plain_{v}"]) | tok(r["en_orig"])))
               for q, r in rows.items()}
        exact = np.mean([tok(r[f"mt_plain_{v}"]) == tok(r["en_orig"]) for r in rows.values()])
        a, b = load(v, "dense-translated"), load(v, "dense-direct")
        thirds = "–"
        if a and b:
            ids = sorted(jac, key=lambda q: jac[q])
            parts = np.array_split(np.array(ids), 3)
            thirds = " / ".join(f"{np.mean([a[q]['nDCG@10'] - b[q]['nDCG@10'] for q in part]):+.3f}" for part in parts)
        md.append(f"| {v} | {np.mean(list(jac.values())):.3f} | {exact:.1%} | {thirds} |")
    (OUT / "overlap.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
    overlap_analysis()
