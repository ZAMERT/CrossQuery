"""Figures for the final report. Data come from the saved test summary, so run from the repo root:

    python scripts/report_figures.py

Writes figures/pipeline.pdf, figures/test_results.pdf and figures/english_gap.pdf (and .png copies).
Needs only matplotlib.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SUMMARY = Path("runs/experiments/v3/bge-m3-2048/summary.md")
OUT = Path("figures")
plt.rcParams.update({"font.size": 9, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "axes.spines.top": False, "axes.spines.right": False})

VERSIONS = ["natural", "full", "mixed"]
VERSION_LABEL = {"natural": "ZH-natural", "full": "ZH-full", "mixed": "ZH-mixed"}
COLORS = {"natural": "#4C72B0", "full": "#DD8452", "mixed": "#55A868"}


def read_test():
    """nDCG@10 for every (variant, system) on the test split, read from the summary table."""
    scores = {}
    for line in SUMMARY.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) > 4 and cells[0] == "test" and re.match(r"^\d", cells[4]):
            scores[(cells[1], cells[2])] = float(cells[4])
    return scores


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, text, color, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    fc=color, ec="#444444", lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.9,
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#444444", shrinkA=1, shrinkB=1))

    def step(y, text):
        ax.text(0.5, y, text, ha="left", va="bottom", fontsize=8, style="italic", color="#333333", zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.6))

    orange, blue, green, grey = "#FBE9D7", "#E4EEF8", "#E3F1E5", "#F2F2F2"
    # Step 1: queries (y 38-46)
    step(47.5, "Step 1: build the Chinese queries")
    box(1, 38, 16, 8, "English titles\n(EN-orig)", grey)
    box(22, 38, 18, 8, "LLM forward\ntranslation\n(GPT-5.6)", orange)
    box(45, 38, 20, 8, "Chinese queries\nZH-full, ZH-mixed,\nZH-natural", orange, bold=True)
    box(70, 38, 22, 8, "Back-translation\nto English\n(Gemma3-12B)", orange)
    arrow(17.4, 42, 21.6, 42)
    arrow(40.4, 42, 44.6, 42)
    arrow(65.4, 42, 69.6, 42)
    # Step 2: first stage (y 20-28)
    step(29.5, "Step 2: first-stage retrieval over 102,556 English posts")
    box(1, 20, 21, 8, "Direct dense\n(BGE-M3,\nChinese query)", blue)
    box(26, 20, 21, 8, "Hybrid RRF\n(BM25 on MT query\n+ direct dense)", blue)
    box(51, 20, 21, 8, "Translate + BM25\n(Pyserini,\nMT query)", blue)
    box(76, 20, 23, 8, "Translated dense\n(BGE-M3,\nMT query)", blue, bold=True)
    arrow(50, 37.6, 11.5, 28.4)
    arrow(52, 37.6, 36.5, 28.4)
    arrow(79, 37.6, 61.5, 28.4)
    arrow(84, 37.6, 87.5, 28.4)
    # Step 3: reranking and evaluation (y 2-10)
    step(11.5, "Step 3: rerank the top-k and evaluate")
    box(33, 2, 38, 8, "Cross-encoder reranking of the top-k\n(bge-reranker-v2-m3)\nfuse dense + Chinese CE scores",
        green, bold=True)
    box(76, 2, 23, 8, "Evaluation\nnDCG@10, MRR@10,\nRecall@100, paired tests", grey)
    arrow(87.5, 19.6, 62, 10.4)
    arrow(71.4, 6, 75.6, 6)
    save(fig, "pipeline")


INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {  # categorical slots 1-3 (validated, all pairs), plus a marker shape for print and colour-blind readers
    "natural": dict(color="#257de0", marker="o", label="ZH-natural"),
    "full":    dict(color="#f47230", marker="s", label="ZH-full"),
    "mixed":   dict(color="#00b894", marker="D", label="ZH-mixed"),
}


def paper_style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=0)


def test_results(scores, ax=None):
    """Dot plot: one row per system, three dots (one per Chinese version), English references as vertical rules."""
    systems = [("translate-bm25", "Translate + BM25"), ("dense-direct", "Direct dense"),
               ("hybrid-rrf-tuned", "Hybrid RRF ($\\alpha$=0.25)"), ("dense-translated", "Translated dense"),
               ("crossquery-quality", "CrossQuery-Quality"), ("rerank-chinese", "CE fusion")]
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(3.4, 2.75))
    paper_style(ax)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    refs = [("bm25-english", "EN BM25"), ("dense-english", "EN dense"), ("rerank-english", "EN CE fusion")]
    for s, label in refs:
        x = scores.get(("english", s))
        if x is None:
            continue
        ax.axvline(x, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.text(x - 0.002, -0.5, label, rotation=90, ha="right", va="bottom", fontsize=6.5, color=MUTED)
    for y, (s, _) in enumerate(systems):
        vals = [scores.get((v, s)) for v in VERSIONS]
        ax.plot([min(vals), max(vals)], [y, y], color="#bdbdbd", lw=1.6, solid_capstyle="round", zorder=2)
        for v, x in zip(VERSIONS, vals):
            st = STYLE[v]
            ax.scatter(x, y, s=26, marker=st["marker"], color=st["color"], edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_yticks(range(len(systems)))
    ax.set_yticklabels([label for _, label in systems], fontsize=8)
    ax.set_ylim(-0.6, len(systems) - 0.4)
    ax.set_xlim(0.22, 0.47)
    ax.set_xticks([0.25, 0.30, 0.35, 0.40, 0.45])
    ax.set_xticklabels(["0.25", "0.30", "0.35", "0.40", "0.45"], fontsize=7.5)
    ax.set_xlabel("nDCG@10 (test)", fontsize=8, color=INK)
    handles = [plt.Line2D([], [], ls="", marker=STYLE[v]["marker"], color=STYLE[v]["color"], markersize=5,
                          markeredgecolor="white", label=STYLE[v]["label"]) for v in VERSIONS]
    ax.legend(handles=handles, ncol=3, fontsize=7, frameon=False, loc="lower center",
              bbox_to_anchor=(0.4, 1.0), handletextpad=0.2, columnspacing=1.0)
    if standalone:
        save(fig, "test_results")


def english_gap(scores, ax=None):
    """Slope chart: Chinese minus English nDCG@10, before and after reranking."""
    pairs = [("dense-translated", "dense-english"), ("rerank-chinese", "rerank-english")]
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(3.2, 2.4))
    paper_style(ax)
    ax.spines["bottom"].set_visible(False)
    ax.axhline(0, color=INK, lw=0.8, zorder=1)
    ax.text(-0.6, 0.0006, "English level", fontsize=6.5, color=MUTED, va="bottom", ha="left")
    for v in VERSIONS:
        st = STYLE[v]
        ys = [scores[(v, zh)] - scores[("english", en)] for zh, en in pairs]
        ax.plot([0, 1], ys, color=st["color"], lw=1.6, zorder=2, solid_capstyle="round")
        ax.scatter([0, 1], ys, s=30, marker=st["marker"], color=st["color"], edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(1.06, ys[1], f"{st['label']}  {ys[1]:+.3f}", va="center", fontsize=7, color=INK)
        ax.text(-0.06, ys[0], f"{ys[0]:+.3f}", va="center", ha="right", fontsize=7, color=INK)
    ax.set_xlim(-0.65, 1.75)
    ax.set_ylim(-0.025, 0.007)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Before reranking\n(dense)", "After reranking\n(CE fusion)"], fontsize=8, linespacing=1.1)
    ax.set_yticks([-0.02, -0.01, 0])
    ax.set_yticklabels(["-0.02", "-0.01", "0"], fontsize=7.5)
    ax.set_ylabel("Chinese $-$ English nDCG@10", fontsize=8, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if standalone:
        save(fig, "english_gap")


def results_panel(scores):
    """Both result figures side by side, for one full-width figure* in the paper."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.55))
    test_results(scores, a)
    english_gap(scores, b)
    a.set_title("(a) Test nDCG@10 by system", fontsize=9, color=INK, loc="left", x=-0.62, y=1.13)
    b.set_title("(b) Gap to the English query", fontsize=9, color=INK, loc="left", x=-0.3, y=1.13)
    save(fig, "results_panel")


if __name__ == "__main__":
    data = read_test()
    print(f"read {len(data)} test results from {SUMMARY}")
    pipeline()
    test_results(data)
    english_gap(data)
    results_panel(data)
