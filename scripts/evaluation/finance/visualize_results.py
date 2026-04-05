"""
Finance Agent — Evaluation Visualiser

Generates thesis figures from the finance evaluation JSON.

Figures produced (PNG + PDF, 300 dpi):
  fig1_finance_results   — scenario pass/fail bar chart with category breakdown
  fig2_tool_coverage     — tool call frequency heatmap per scenario
  fig3_finance_summary   — summary metrics: pass rate, confidence, latency

Output dir: evaluations/finance/thesis_figures/

Usage:
    python scripts/evaluation/finance/visualize_results.py
    python scripts/evaluation/finance/visualize_results.py --file path/to/finance_eval.json

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[3]
EVAL_DIR = BASE_DIR / "evaluations" / "finance"
FIG_DIR  = EVAL_DIR / "thesis_figures"

# Bahria University palette
BU_NAVY  = "#1B2A6B"
BU_GOLD  = "#C9A84C"
PASS_CLR = "#16A34A"
FAIL_CLR = "#DC2626"
NEUTRAL  = "#94A3B8"

CATEGORY_COLORS = {
    "db_actions":       "#2563EB",   # blue
    "tool_calling":     "#7C3AED",   # violet
    "reasoning_quality":"#D97706",   # amber
}

CATEGORY_LABELS = {
    "db_actions":       "Category 1: DB Actions",
    "tool_calling":     "Category 2: Tool-Calling",
    "reasoning_quality":"Category 3: Reasoning Quality",
}


def load_latest(path: Path | None = None) -> dict:
    if path:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    files = sorted(EVAL_DIR.glob("finance_eval_*.json"), reverse=True)
    if not files:
        print("ERROR: No finance_eval_*.json found. Run evaluate_finance_agent.py first.")
        sys.exit(1)
    print(f"Loading: {files[0].name}")
    with open(files[0], encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"{name}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"  Saved: {out.name}")
    plt.close(fig)


# ── Figure 1: Scenario pass/fail ──────────────────────────────────────────────

def fig1_scenario_results(data: dict) -> None:
    scenarios = data["scenarios"]
    ids       = [s["scenario_id"] for s in scenarios]
    passed    = [s["passed"] for s in scenarios]
    cats      = [s["category"] for s in scenarios]
    confs     = [s["confidence"] for s in scenarios]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                    gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle("Finance Agent — Scenario Evaluation Results",
                 fontsize=14, fontweight="bold", color=BU_NAVY)

    # top: pass/fail bars
    bar_colors = [PASS_CLR if p else FAIL_CLR for p in passed]
    cat_edge   = [CATEGORY_COLORS.get(c, NEUTRAL) for c in cats]
    bars = ax1.bar(ids, [1]*len(ids), color=bar_colors, edgecolor=cat_edge, linewidth=2.5)

    # confidence dots
    ax1_twin = ax1.twinx()
    ax1_twin.plot(ids, confs, "o--", color=BU_NAVY, markersize=6, linewidth=1.5,
                  label="Confidence", alpha=0.8)
    ax1_twin.axhline(0.70, color=BU_GOLD, linestyle=":", linewidth=1.2, alpha=0.7)
    ax1_twin.set_ylim(0, 1.1)
    ax1_twin.set_ylabel("Agent Confidence", color=BU_NAVY, fontsize=9)
    ax1_twin.tick_params(axis="y", labelcolor=BU_NAVY)

    ax1.set_ylim(0, 1.3)
    ax1.set_yticks([])
    ax1.set_ylabel("Pass / Fail", fontsize=10)
    ax1.set_xticklabels(ids, rotation=45, ha="right", fontsize=9)

    # category dividers
    prev_cat = None
    for i, cat in enumerate(cats):
        if cat != prev_cat and i > 0:
            ax1.axvline(i - 0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        prev_cat = cat

    # status text on bars
    for i, (p, bar) in enumerate(zip(passed, bars)):
        ax1.text(i, 0.5, "✓" if p else "✗", ha="center", va="center",
                 fontsize=13, color="white", fontweight="bold")

    # legend
    legend_elements = [
        mpatches.Patch(color=PASS_CLR, label="Pass"),
        mpatches.Patch(color=FAIL_CLR, label="Fail"),
    ]
    for cat, color in CATEGORY_COLORS.items():
        legend_elements.append(mpatches.Patch(facecolor="white", edgecolor=color,
                                               linewidth=2.5, label=CATEGORY_LABELS[cat]))
    ax1.legend(handles=legend_elements, loc="upper right", fontsize=8, ncol=2)

    # bottom: category pass rates
    cat_order = ["db_actions", "tool_calling", "reasoning_quality"]
    by_cat    = data["metrics"].get("by_category", {})
    cat_rates = [by_cat.get(c, {}).get("pass_rate", 0) * 100 for c in cat_order]
    cat_labels = [CATEGORY_LABELS.get(c, c) for c in cat_order]
    bar_colors2 = [CATEGORY_COLORS.get(c, NEUTRAL) for c in cat_order]

    ax2.bar(cat_labels, cat_rates, color=bar_colors2, alpha=0.85, edgecolor="white")
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Pass Rate (%)", fontsize=9)
    ax2.axhline(100, color=PASS_CLR, linestyle="--", linewidth=1, alpha=0.6)
    for i, v in enumerate(cat_rates):
        ax2.text(i, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=8)

    plt.tight_layout()
    save_fig(fig, "fig1_finance_results")


# ── Figure 2: Tool call frequency heatmap ────────────────────────────────────

def fig2_tool_heatmap(data: dict) -> None:
    scenarios = data["scenarios"]
    all_tools = sorted({t for s in scenarios for t in s["tools_called"]})
    if not all_tools:
        print("  SKIP fig2: no tool calls recorded")
        return

    ids   = [s["scenario_id"] for s in scenarios]
    matrix = np.zeros((len(all_tools), len(ids)), dtype=int)
    for j, s in enumerate(scenarios):
        for t in s["tools_called"]:
            if t in all_tools:
                i = all_tools.index(t)
                matrix[i, j] = 1

    fig, ax = plt.subplots(figsize=(14, max(4, len(all_tools) * 0.7)))
    fig.suptitle("Finance Agent — Tool Call Coverage per Scenario",
                 fontsize=13, fontweight="bold", color=BU_NAVY)

    im = ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0, vmax=1.2)

    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels(ids, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(all_tools)))
    ax.set_yticklabels(all_tools, fontsize=9)
    ax.set_xlabel("Scenario", fontsize=10)
    ax.set_ylabel("Tool", fontsize=10)

    # pass/fail colour band on top
    passed = [s["passed"] for s in scenarios]
    for j, p in enumerate(passed):
        ax.add_patch(plt.Rectangle(
            (j - 0.5, len(all_tools) - 0.5), 1, 0.4,
            color=PASS_CLR if p else FAIL_CLR, alpha=0.6, transform=ax.transData,
            clip_on=False,
        ))

    # annotate cells
    for i in range(len(all_tools)):
        for j in range(len(ids)):
            if matrix[i, j]:
                ax.text(j, i, "●", ha="center", va="center", fontsize=10, color=BU_NAVY)

    plt.tight_layout()
    save_fig(fig, "fig2_tool_coverage")


# ── Figure 3: Summary metrics ─────────────────────────────────────────────────

def fig3_summary(data: dict) -> None:
    m   = data["metrics"]
    meta = data.get("meta", {})

    fig = plt.figure(figsize=(14, 6))
    fig.suptitle("Finance Agent — Evaluation Summary",
                 fontsize=14, fontweight="bold", color=BU_NAVY)

    gs = fig.add_gridspec(1, 3, wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    # Overall pass rate donut
    passed = m["passed"]
    failed = m["failed"]
    ax1.pie([passed, failed],
            labels=["Pass", "Fail"],
            colors=[PASS_CLR, FAIL_CLR],
            startangle=90,
            wedgeprops={"width": 0.5},
            autopct="%1.0f%%",
            textprops={"fontsize": 11})
    ax1.set_title(f"Overall Pass Rate\n{passed}/{m['total']} scenarios",
                  fontsize=11, color=BU_NAVY)

    # Per-category pass rates
    cat_order  = ["db_actions", "tool_calling", "reasoning_quality"]
    cat_labels = ["Cat 1\nDB Actions", "Cat 2\nTool-Calling", "Cat 3\nReasoning"]
    by_cat     = m.get("by_category", {})
    cat_rates  = [by_cat.get(c, {}).get("pass_rate", 0) * 100 for c in cat_order]
    bar_colors = [CATEGORY_COLORS.get(c, NEUTRAL) for c in cat_order]

    ax2.bar(cat_labels, cat_rates, color=bar_colors, alpha=0.9, edgecolor="white", width=0.55)
    ax2.set_ylim(0, 115)
    ax2.axhline(100, color=PASS_CLR, linestyle="--", linewidth=1, alpha=0.6)
    ax2.set_ylabel("Pass Rate (%)", fontsize=9)
    ax2.set_title("Pass Rate by Category", fontsize=11, color=BU_NAVY)
    for i, v in enumerate(cat_rates):
        ax2.text(i, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=10,
                 fontweight="bold", color=BU_NAVY)
    ax2.tick_params(axis="x", labelsize=9)

    # Summary table
    ax3.axis("off")
    rows = [
        ["Metric",              "Value"],
        ["Scenarios run",       str(m["total"])],
        ["Pass rate",           f"{m['pass_rate']*100:.1f}%"],
        ["Avg confidence",      f"{m['avg_confidence']:.3f}"],
        ["Avg latency",         f"{m['avg_latency_ms']:.0f} ms"],
        ["Distinct tools used", str(len(m.get("tool_frequency", {})))],
        ["Evaluation date",     meta.get("date", "N/A")],
    ]
    tbl = ax3.table(cellText=rows[1:], colLabels=rows[0],
                    loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.2, 1.6)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor(BU_NAVY)
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#F1F5F9")
    ax3.set_title("Key Metrics", fontsize=11, color=BU_NAVY)

    plt.tight_layout()
    save_fig(fig, "fig3_finance_summary")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Finance agent visualiser")
    parser.add_argument("--file", type=Path, default=None)
    args = parser.parse_args()

    sys.path.insert(0, str(BASE_DIR))

    data = load_latest(args.file)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("\nGenerating thesis figures...")
    fig1_scenario_results(data)
    fig2_tool_heatmap(data)
    fig3_summary(data)
    print("Done.")


if __name__ == "__main__":
    main()
