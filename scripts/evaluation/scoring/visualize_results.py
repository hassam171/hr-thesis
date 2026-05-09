"""
Resume Scoring Agent — Evaluation Visualiser

Generates thesis figures from the scoring evaluation JSON.

Figures produced (PNG + PDF, 300 dpi):
  fig1_scoring_overview   — MAE, RMSE, Pearson r summary bar chart
  fig2_section_mae        — Per-section MAE comparison bar chart
  fig3_fit_level_matrix   — Confusion matrix: predicted vs GT fit level
  fig4_domain_comparison  — MAE and Pearson r by domain
  fig5_scatter_overall    — Predicted vs GT overall score scatter plot
  fig6_confidence_dist    — Confidence level distribution pie + histogram
  fig7_pair_type          — Matched vs mismatched MAE comparison

Output dir: evaluations/scoring/thesis_figures/

Usage:
    python scripts/evaluation/scoring/visualize_results.py
    python scripts/evaluation/scoring/visualize_results.py --file path/to/eval.json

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
from matplotlib.lines import Line2D
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[3]
EVAL_DIR = BASE_DIR / "evaluations" / "scoring"
FIG_DIR  = EVAL_DIR / "thesis_figures"

BU_NAVY  = "#1B2A6B"
BU_GOLD  = "#C9A84C"
BU_LIGHT = "#E8EBF5"
PASS_CLR = "#16A34A"
FAIL_CLR = "#DC2626"
NEUTRAL  = "#94A3B8"

FIT_LEVELS = ["Poor Fit", "Weak Fit", "Moderate Fit", "Good Fit", "Excellent Fit"]
SECTIONS   = ["basic_info", "skills", "experience", "education", "self_evaluation"]


def _load_latest(file_path: str | None = None) -> dict:
    if file_path:
        with open(file_path, encoding="utf-8") as f:
            return json.load(f)

    candidates = sorted(EVAL_DIR.glob("scoring_eval_*.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No scoring_eval_*.json found in {EVAL_DIR}")
    with open(candidates[-1], encoding="utf-8") as f:
        return json.load(f)


def _save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(
            FIG_DIR / f"{name}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.35,
            facecolor="white",
        )
    plt.close(fig)
    print(f"  Saved {name}.{{png,pdf}}")


# ── fig 1 — overview metrics ──────────────────────────────────────────────────

def fig1_overview(data: dict) -> None:
    o = data["metrics"]["overall"]
    labels = ["MAE", "RMSE", "Pearson r", "Exact Fit %", "Within-1 %", "Tier Match %"]
    values = [
        o.get("mae", 0),
        o.get("rmse", 0),
        o.get("pearson_r", 0),
        o.get("exact_fit_pct", 0) / 100,
        o.get("within1_fit_pct", 0) / 100,
        o.get("tier_match_pct", 0) / 100,
    ]
    colors_bar = [FAIL_CLR, FAIL_CLR, BU_NAVY, PASS_CLR, PASS_CLR, BU_GOLD]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, values, color=colors_bar, width=0.55, edgecolor="white", linewidth=1.2)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylim(0, max(values) * 1.3)
    ri = data.get("run_info", {})
    subtitle = (
        f"N={ri.get('n_pairs', '?')} pairs  |  Model: {ri.get('model', '?')}  |  "
        f"Mode: {ri.get('eval_mode', ri.get('mode', '?'))}"
    )
    ax.set_title(
        "Resume Scoring Agent — Aggregate Evaluation Metrics\n" + subtitle,
        fontsize=12,
        fontweight="bold",
        color=BU_NAVY,
    )
    ax.set_ylabel("Score / Ratio", fontsize=11)
    ax.axhline(1.0, color=NEUTRAL, linewidth=0.8, linestyle="--")
    ax.set_facecolor(BU_LIGHT)
    ax.grid(axis="y", alpha=0.3)

    _save(fig, "fig1_scoring_overview")


# ── fig 2 — per-section MAE ───────────────────────────────────────────────────

def fig2_section_mae(data: dict) -> None:
    ps = data["metrics"]["per_section"]
    sections = [s for s in SECTIONS if s in ps]
    maes = [ps[s]["mae"] for s in sections]
    mes  = [ps[s]["me"]  for s in sections]

    labels = [s.replace("_", " ").title() for s in sections]
    x = np.arange(len(sections))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width/2, maes, width, label="MAE", color=BU_NAVY, alpha=0.85)
    b2 = ax.bar(x + width/2, mes,  width, label="ME (bias)", color=BU_GOLD, alpha=0.85)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Score Error", fontsize=11)
    ax.set_title("Per-Section Scoring Error (MAE vs Mean Error)", fontsize=13, fontweight="bold", color=BU_NAVY)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.legend(fontsize=10, loc="upper right", bbox_to_anchor=(1.0, 1.0), framealpha=0.95)
    ax.set_facecolor(BU_LIGHT)
    ax.grid(axis="y", alpha=0.3)

    _save(fig, "fig2_section_mae")


# ── fig 3 — fit-level confusion matrix ───────────────────────────────────────

def fig3_fit_confusion(data: dict) -> None:
    pairs = [p for p in data.get("per_pair", []) if p.get("pred_fit_level") and p.get("gt_fit")]
    n = len(FIT_LEVELS)
    matrix = np.zeros((n, n), dtype=int)

    for p in pairs:
        pred_idx = FIT_LEVELS.index(p["pred_fit_level"]) if p["pred_fit_level"] in FIT_LEVELS else -1
        gt_idx   = FIT_LEVELS.index(p["gt_fit"])         if p["gt_fit"]         in FIT_LEVELS else -1
        if pred_idx >= 0 and gt_idx >= 0:
            matrix[gt_idx][pred_idx] += 1

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    short = [l.replace(" Fit", "") for l in FIT_LEVELS]
    ax.set_xticklabels(short, fontsize=10)
    ax.set_yticklabels(short, fontsize=10)
    ax.set_xlabel("Predicted Fit Level", fontsize=11)
    ax.set_ylabel("Ground Truth Fit Level", fontsize=11)
    ax.set_title("Fit Level Confusion Matrix", fontsize=13, fontweight="bold", color=BU_NAVY)

    for i in range(n):
        for j in range(n):
            val = matrix[i, j]
            color = "white" if val > matrix.max() / 2 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=11)

    plt.colorbar(im, ax=ax, shrink=0.8, label="Count")
    fig.tight_layout()
    _save(fig, "fig3_fit_confusion")


# ── fig 4 — domain comparison ─────────────────────────────────────────────────

def fig4_domain(data: dict) -> None:
    pd = data["metrics"]["per_domain"]
    if not pd:
        print("  fig4 skipped — no per-domain data")
        return

    domains = list(pd.keys())
    maes    = [pd[d]["mae"] for d in domains]
    rs      = [pd[d]["pearson_r"] for d in domains]
    ns      = [pd[d]["n"] for d in domains]

    x = np.arange(len(domains))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    bars = ax1.bar(x, maes, color=BU_NAVY, alpha=0.85, width=0.5)
    for bar, val, n_val in zip(bars, maes, ns):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.3f}\n(n={n_val})", ha="center", va="bottom", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([d.upper() for d in domains], fontsize=11)
    ax1.set_ylabel("MAE", fontsize=11)
    ax1.set_title("MAE by Domain", fontsize=12, fontweight="bold", color=BU_NAVY)
    ax1.set_facecolor(BU_LIGHT)
    ax1.grid(axis="y", alpha=0.3)

    bars2 = ax2.bar(x, rs, color=BU_GOLD, alpha=0.85, width=0.5)
    for bar, val in zip(bars2, rs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels([d.upper() for d in domains], fontsize=11)
    ax2.set_ylabel("Pearson r", fontsize=11)
    ax2.set_ylim(0, 1.1)
    ax2.set_title("Pearson r by Domain", fontsize=12, fontweight="bold", color=BU_NAVY)
    ax2.set_facecolor(BU_LIGHT)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Domain-Wise Scoring Performance", fontsize=13, fontweight="bold", color=BU_NAVY)
    fig.tight_layout()
    _save(fig, "fig4_domain_comparison")


# ── fig 5 — scatter predicted vs GT ──────────────────────────────────────────

def fig5_scatter(data: dict) -> None:
    pairs = [p for p in data.get("per_pair", [])
             if p.get("pred_overall") is not None and p.get("gt_overall") is not None]
    if not pairs:
        print("  fig5 skipped — no per-pair data")
        return

    gt_vals   = [p["gt_overall"]   for p in pairs]
    pred_vals = [p["pred_overall"] for p in pairs]
    domains   = [p.get("_domain", "unknown") for p in pairs]

    domain_colors = {"finance": BU_NAVY, "hr": BU_GOLD, "it": PASS_CLR, "unknown": NEUTRAL}
    colors_pts = [domain_colors.get(d, NEUTRAL) for d in domains]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(gt_vals, pred_vals, c=colors_pts, s=45, alpha=0.8, edgecolors="white", linewidth=0.5)

    # Perfect prediction line
    lim = [0, 10]
    ax.plot(lim, lim, "--", color="black", linewidth=1.0, alpha=0.5, label="Perfect prediction")

    reg_label = "OLS regression"
    if len(gt_vals) >= 2:
        m, b = np.polyfit(gt_vals, pred_vals, 1)
        xfit = np.linspace(min(gt_vals), max(gt_vals), 100)
        ax.plot(xfit, m * xfit + b, "-", color=FAIL_CLR, linewidth=1.5)
        reg_label = f"OLS regression (slope={m:.2f})"

    r = data["metrics"]["overall"].get("pearson_r", 0)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 10.5)
    ax.set_xlabel("Ground Truth Overall Score", fontsize=12)
    ax.set_ylabel("Predicted Overall Score", fontsize=12)
    ax.set_title(f"Predicted vs Ground Truth Scores (Pearson r = {r:.4f})",
                 fontsize=12, fontweight="bold", color=BU_NAVY)
    ax.set_facecolor(BU_LIGHT)
    ax.grid(alpha=0.3)

    patch_handles = [mpatches.Patch(color=c, label=d.upper()) for d, c in domain_colors.items() if d != "unknown"]
    line_handles = [
        Line2D([0], [0], color="black", linestyle="--", linewidth=1.0, label="Perfect prediction"),
        Line2D([0], [0], color=FAIL_CLR, linestyle="-", linewidth=1.5, label=reg_label),
    ]
    ax.legend(
        handles=patch_handles + line_handles,
        fontsize=9,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        framealpha=0.95,
    )

    _save(fig, "fig5_scatter_overall")


# ── fig 6 — confidence distribution ──────────────────────────────────────────

def fig6_confidence(data: dict) -> None:
    pairs = [p for p in data.get("per_pair", []) if p.get("pred_confidence") is not None]
    if not pairs:
        print("  fig6 skipped — no confidence data")
        return

    confs      = [p["pred_confidence"] for p in pairs]
    conf_levels = [p.get("pred_confidence_level", "unknown") for p in pairs]

    level_order  = ["very_high", "high", "medium", "low", "very_low"]
    level_colors = [PASS_CLR, "#22C55E", BU_GOLD, "#F97316", FAIL_CLR]
    level_counts = [conf_levels.count(l) for l in level_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Pie chart
    non_zero = [(l, c, col) for l, c, col in zip(level_order, level_counts, level_colors) if c > 0]
    wedges, _t, autotexts = ax1.pie(
        [x[1] for x in non_zero],
        labels=None,
        colors=[x[2] for x in non_zero],
        autopct="%1.0f%%",
        pctdistance=0.72,
        startangle=90,
        textprops={"fontsize": 9},
        wedgeprops={"linewidth": 1, "edgecolor": "white"},
    )
    for t in autotexts:
        t.set_fontsize(9)
    leg_lbl = [f"{x[0].replace('_', ' ').title()} (n={x[1]})" for x in non_zero]
    ax1.legend(
        wedges,
        leg_lbl,
        title="Band",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=9,
        borderaxespad=0,
    )
    ax1.set_title("Confidence Level Distribution", fontsize=12, fontweight="bold", color=BU_NAVY)

    # Histogram
    ax2.hist(confs, bins=20, color=BU_NAVY, alpha=0.8, edgecolor="white")
    ax2.axvline(np.mean(confs), color=BU_GOLD, linewidth=2.0, linestyle="--", label=f"Mean = {np.mean(confs):.3f}")
    ax2.set_xlabel("Confidence Score", fontsize=11)
    ax2.set_ylabel("Count", fontsize=11)
    ax2.set_title("Confidence Score Distribution", fontsize=12, fontweight="bold", color=BU_NAVY)
    ax2.legend(fontsize=10)
    ax2.set_facecolor(BU_LIGHT)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Agent Confidence Analysis", fontsize=13, fontweight="bold", color=BU_NAVY)
    fig.tight_layout()
    _save(fig, "fig6_confidence_dist")


# ── fig 7 — matched vs mismatched ────────────────────────────────────────────

def fig7_pair_type(data: dict) -> None:
    ppt = data["metrics"].get("per_pair_type", {})
    if not ppt or len(ppt) < 2:
        print("  fig7 skipped — insufficient pair type data")
        return

    types = list(ppt.keys())
    maes  = [ppt[t]["mae"] for t in types]
    rs    = [ppt[t]["pearson_r"] for t in types]
    ns    = [ppt[t]["n"] for t in types]

    x = np.arange(len(types))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    bars1 = ax1.bar(x, maes, color=[BU_NAVY, BU_GOLD], alpha=0.85, width=0.4)
    for bar, val, n_val in zip(bars1, maes, ns):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.3f}\n(n={n_val})", ha="center", va="bottom", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels([t.replace("_", " ").title() for t in types], fontsize=11)
    ax1.set_ylabel("MAE", fontsize=11)
    ax1.set_title("MAE: Matched vs Mismatched", fontsize=12, fontweight="bold", color=BU_NAVY)
    ax1.set_facecolor(BU_LIGHT)
    ax1.grid(axis="y", alpha=0.3)

    bars2 = ax2.bar(x, rs, color=[BU_NAVY, BU_GOLD], alpha=0.85, width=0.4)
    for bar, val in zip(bars2, rs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels([t.replace("_", " ").title() for t in types], fontsize=11)
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel("Pearson r", fontsize=11)
    ax2.set_title("Pearson r: Matched vs Mismatched", fontsize=12, fontweight="bold", color=BU_NAVY)
    ax2.set_facecolor(BU_LIGHT)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Matched vs Mismatched Resume-JD Pair Performance", fontsize=13, fontweight="bold", color=BU_NAVY)
    fig.tight_layout()
    _save(fig, "fig7_pair_type")


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Visualise scoring evaluation results")
    parser.add_argument("--file", default=None, help="Path to scoring_eval_*.json")
    args = parser.parse_args()

    print("\nLoading evaluation data...")
    data = _load_latest(args.file)

    ri = data.get("run_info", {})
    print(f"  Loaded: {ri.get('n_pairs', '?')} pairs  model={ri.get('model', '?')}")
    print(f"  Generating thesis figures to: {FIG_DIR}\n")

    fig1_overview(data)
    fig2_section_mae(data)
    fig3_fit_confusion(data)
    fig4_domain(data)
    fig5_scatter(data)
    fig6_confidence(data)
    fig7_pair_type(data)

    print(f"\n  All figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
