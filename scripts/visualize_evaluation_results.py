"""
Thesis Figure Generator — Full Weight Assignment Evaluation (20 JDs)

Reads the latest results_{timestamp}.json from evaluations/weight_assignment/
and produces six publication-quality figures saved as PNG (300 dpi) + PDF:

  Figure 1 — Summary metrics table (MAE, ME, Pearson r per section + overall)
  Figure 2 — MAE per section: bar chart with range bands
  Figure 3 — Signed bias (ME) per section: diverging bars
  Figure 4 — Pearson r per section + overall
  Figure 5 — Predicted vs Ground Truth scatter (5 sub-panels)
  Figure 6 — Run diagnostics (few-shots used, latency, attempts distribution)

All figures are also combined into one multi-page PDF:
    evaluations/weight_assignment/thesis_figures/thesis_weight_evaluation.pdf

Usage:
    python scripts/visualize_evaluation_results.py
    python scripts/visualize_evaluation_results.py --file path/to/results.json

Author: Hassam Kafeel
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
import numpy as np

# ── paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
EVAL_DIR  = BASE_DIR / "evaluations" / "weight_assignment"
OUT_DIR   = EVAL_DIR / "thesis_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SECTIONS = ["basic_info", "skills", "experience", "education", "self_evaluation"]
LABELS   = ["Basic Info", "Skills", "Experience", "Education", "Self-Eval"]

# Colour palette
C = {
    "blue":        "#2563EB",
    "light_blue":  "#DBEAFE",
    "green":       "#10B981",
    "red":         "#EF4444",
    "orange":      "#F59E0B",
    "purple":      "#8B5CF6",
    "gray":        "#6B7280",
    "light_gray":  "#F3F4F6",
    "dark":        "#1E3A5F",
    "grid":        "#E5E7EB",
}

SECTION_COLORS = [C["blue"], C["green"], C["orange"], C["purple"], C["red"]]


# ── helpers ───────────────────────────────────────────────────────────────────

def load_latest(path: Path | None = None) -> dict:
    if path:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    files = sorted(EVAL_DIR.glob("results_*.json"), reverse=True)
    if not files:
        print("ERROR: No results_*.json found in", EVAL_DIR)
        sys.exit(1)
    print(f"Loading: {files[0].name}")
    with open(files[0], encoding="utf-8") as f:
        return json.load(f)


def save(fig: plt.Figure, name: str) -> tuple[Path, Path]:
    png = OUT_DIR / f"{name}.png"
    pdf = OUT_DIR / f"{name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    return png, pdf


def style_ax(ax: plt.Axes, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=C["grid"], linewidth=0.7, zorder=0)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(C["grid"])
    ax.spines["bottom"].set_color(C["grid"])
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", color=C["dark"], pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color=C["gray"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color=C["gray"])
    ax.tick_params(colors=C["gray"])


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Summary Metrics Table
# ══════════════════════════════════════════════════════════════════════════════

def fig1_metrics_table(data: dict) -> plt.Figure:
    metrics = data["metrics"]
    meta    = data["metadata"]

    rows = []
    for sec, lbl in zip(SECTIONS, LABELS):
        m = metrics[sec]
        rows.append([lbl, f"{m['mae']:.4f}", f"{m['me']:+.4f}",
                     f"{m['pearson_r']:.4f}"])
    m = metrics["overall"]
    rows.append(["OVERALL", f"{m['mae']:.4f}", f"{m['me']:+.4f}",
                 f"{m['pearson_r']:.4f}"])

    fig, ax = plt.subplots(figsize=(9, 4), facecolor="white")
    ax.axis("off")

    col_labels = ["Section", "MAE ↓", "ME (bias)", "Pearson r ↑"]
    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        bbox=[0, 0.15, 1, 0.82],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)

    # Header style
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor(C["blue"])
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_height(0.14)

    # Stripe rows; bold overall row
    for i, row in enumerate(rows):
        for j in range(len(col_labels)):
            cell = table[i + 1, j]
            if i == len(rows) - 1:   # overall row
                cell.set_facecolor("#DBEAFE")
                cell.set_text_props(fontweight="bold", color=C["dark"])
            else:
                cell.set_facecolor("white" if i % 2 == 0 else C["light_gray"])
                cell.set_text_props(color=C["dark"])
            cell.set_height(0.12)
            # colour ME cells
            if j == 2 and i < len(rows) - 1:
                val = float(row[2])
                if val > 0.05:
                    cell.set_text_props(color="#DC2626")
                elif val < -0.05:
                    cell.set_text_props(color="#2563EB")

    fig.suptitle("Table: Weight Assignment Agent — Evaluation Metrics (20 JDs)",
                 fontsize=13, fontweight="bold", color=C["dark"], y=1.01)

    caption = (
        f"Model: {meta['model']}  |  Test set: {meta['test_set_size']} JDs  |  "
        f"Successful: {meta['successful']}  |  Threshold: {meta['threshold']}  |  "
        f"Total time: {meta['total_elapsed_s']:.0f}s\n"
        "MAE = Mean Absolute Error (lower is better).  "
        "ME = Mean Error (positive = over-assignment, negative = under-assignment).  "
        "Pearson r = ranking consistency with ground truth (higher is better)."
    )
    fig.text(0.5, 0.02, caption, ha="center", va="bottom",
             fontsize=8, color=C["gray"], style="italic", linespacing=1.5)

    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — MAE per Section
# ══════════════════════════════════════════════════════════════════════════════

def fig2_mae(data: dict) -> plt.Figure:
    metrics = data["metrics"]
    mae_vals = [metrics[s]["mae"] for s in SECTIONS]
    overall_mae = metrics["overall"]["mae"]

    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    x = np.arange(len(SECTIONS))

    bars = ax.bar(x, mae_vals, color=SECTION_COLORS, width=0.5, zorder=3)
    ax.axhline(overall_mae, color=C["dark"], linewidth=1.5,
               linestyle="--", zorder=4, label=f"Overall MAE = {overall_mae:.4f}")

    for bar, val in zip(bars, mae_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10,
                fontweight="bold", color=C["dark"])

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=11)
    ax.set_ylim(0, max(mae_vals) * 1.4)
    ax.legend(fontsize=10, framealpha=0.9)
    style_ax(ax,
             title="Figure 2: Mean Absolute Error (MAE) per Resume Section",
             ylabel="MAE (weight points)")

    fig.text(0.5, 0.01,
             "MAE measures the average magnitude of the agent's deviation from "
             "ground-truth weights. Lower = better. "
             "Dashed line = overall MAE across all sections.",
             ha="center", va="bottom", fontsize=8.5, color=C["gray"], style="italic")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Signed Bias (ME) per Section
# ══════════════════════════════════════════════════════════════════════════════

def fig3_bias(data: dict) -> plt.Figure:
    metrics = data["metrics"]
    me_vals = [metrics[s]["me"] for s in SECTIONS]

    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    x = np.arange(len(SECTIONS))
    colors = [C["red"] if v > 0 else C["blue"] for v in me_vals]

    bars = ax.bar(x, me_vals, color=colors, width=0.5, zorder=3)
    ax.axhline(0, color=C["dark"], linewidth=1.0, zorder=4)

    for bar, val in zip(bars, me_vals):
        offset = 0.003 if val >= 0 else -0.006
        va = "bottom" if val >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width() / 2, val + offset,
                f"{val:+.4f}", ha="center", va=va,
                fontsize=10, fontweight="bold", color=C["dark"])

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=11)
    ax.set_ylim(min(me_vals) * 1.6, max(me_vals) * 1.6 + 0.05)

    over_patch  = mpatches.Patch(color=C["red"],  label="Over-assignment (positive bias)")
    under_patch = mpatches.Patch(color=C["blue"], label="Under-assignment (negative bias)")
    ax.legend(handles=[over_patch, under_patch], fontsize=10, framealpha=0.9)

    style_ax(ax,
             title="Figure 3: Mean Error (Signed Bias) per Resume Section",
             ylabel="ME (weight points)")

    fig.text(0.5, 0.01,
             "ME = mean of (predicted − ground truth). "
             "Red bars: agent assigns higher weights than human annotators (over). "
             "Blue bars: agent assigns lower weights (under). "
             "Values near 0 indicate unbiased assignment.",
             ha="center", va="bottom", fontsize=8.5, color=C["gray"], style="italic")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Pearson r per Section
# ══════════════════════════════════════════════════════════════════════════════

def fig4_pearson(data: dict) -> plt.Figure:
    metrics = data["metrics"]
    r_vals   = [metrics[s]["pearson_r"] for s in SECTIONS]
    r_overall = metrics["overall"]["pearson_r"]

    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    x = np.arange(len(SECTIONS))

    bar_colors = [C["green"] if r >= 0.85 else C["orange"] if r >= 0.70 else C["red"]
                  for r in r_vals]
    bars = ax.bar(x, r_vals, color=bar_colors, width=0.5, zorder=3)

    # Reference lines
    for thresh, label, ls in [(0.90, "Excellent (0.90)", "--"),
                               (0.75, "Good (0.75)", ":"),
                               (0.60, "Moderate (0.60)", "-.")]:
        ax.axhline(thresh, color=C["gray"], linewidth=1, linestyle=ls,
                   label=label, alpha=0.8)

    ax.axhline(r_overall, color=C["dark"], linewidth=2, linestyle="-",
               label=f"Overall r = {r_overall:.4f}")

    for bar, val in zip(bars, r_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=C["dark"])

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9, framealpha=0.9, loc="lower right")

    style_ax(ax,
             title="Figure 4: Pearson Correlation (r) — Agent vs Ground Truth",
             ylabel="Pearson r")

    fig.text(0.5, 0.01,
             "Pearson r measures ranking consistency between agent-assigned weights "
             "and human ground-truth weights across all 20 test JDs. "
             "Green = excellent (≥0.90), Orange = good (≥0.75), Red = needs improvement.",
             ha="center", va="bottom", fontsize=8.5, color=C["gray"], style="italic")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Predicted vs Ground Truth Scatter (5 sub-panels)
# ══════════════════════════════════════════════════════════════════════════════

def fig5_scatter(data: dict) -> plt.Figure:
    run_log = [r for r in data["run_log"] if r["status"] == "ok"]
    metrics = data["metrics"]

    fig, axes = plt.subplots(1, 5, figsize=(16, 4.5), facecolor="white")
    fig.subplots_adjust(wspace=0.35, bottom=0.2)

    for ax, sec, lbl, color in zip(axes, SECTIONS, LABELS, SECTION_COLORS):
        pred = [r["predicted"][sec] for r in run_log]
        gt   = [r["ground_truth"][sec] for r in run_log]

        ax.scatter(gt, pred, color=color, s=55, alpha=0.85, zorder=3,
                   edgecolors="white", linewidths=0.5)

        # Perfect prediction line
        lo = min(min(gt), min(pred)) - 0.1
        hi = max(max(gt), max(pred)) + 0.1
        ax.plot([lo, hi], [lo, hi], color=C["gray"], linewidth=1,
                linestyle="--", zorder=2, alpha=0.7)

        r = metrics[sec]["pearson_r"]
        mae = metrics[sec]["mae"]
        ax.set_title(lbl, fontsize=10, fontweight="bold", color=C["dark"])
        ax.set_xlabel("Ground Truth", fontsize=8.5, color=C["gray"])
        ax.set_ylabel("Predicted", fontsize=8.5, color=C["gray"])
        ax.text(0.05, 0.93, f"r = {r:.3f}\nMAE = {mae:.3f}",
                transform=ax.transAxes, fontsize=8, color=C["dark"],
                va="top", bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
        style_ax(ax)

    fig.suptitle("Figure 5: Predicted vs Ground-Truth Weights — Scatter Plots (20 JDs)",
                 fontsize=13, fontweight="bold", color=C["dark"], y=1.02)
    fig.text(0.5, 0.01,
             "Each point represents one test JD. Points on the dashed diagonal = "
             "perfect prediction. "
             "Tight clustering around the diagonal indicates high accuracy. "
             "r and MAE are shown per panel.",
             ha="center", va="bottom", fontsize=8.5, color=C["gray"], style="italic")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 — Run Diagnostics
# ══════════════════════════════════════════════════════════════════════════════

def fig6_diagnostics(data: dict) -> plt.Figure:
    run_log    = [r for r in data["run_log"] if r["status"] == "ok"]
    meta       = data["metadata"]

    few_shots  = [r["few_shots_used"] for r in run_log]
    attempts   = [r["attempts"]       for r in run_log]
    latencies  = [r["latency_ms"] / 1000 for r in run_log]   # seconds
    domains    = [r["domain"]          for r in run_log]

    fig = plt.figure(figsize=(14, 5), facecolor="white")
    fig.subplots_adjust(wspace=0.35, bottom=0.18)
    gs = GridSpec(1, 3, figure=fig)

    # ── panel A: few-shots used distribution ──────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for f in few_shots:
        counts[f] = counts.get(f, 0) + 1
    xs = list(counts.keys())
    ys = list(counts.values())
    ax1.bar(xs, ys, color=C["blue"], width=0.5, zorder=3)
    for x, y in zip(xs, ys):
        if y > 0:
            ax1.text(x, y + 0.15, str(y), ha="center", va="bottom",
                     fontsize=11, fontweight="bold", color=C["dark"])
    ax1.set_xticks(xs)
    ax1.set_xlabel("Few-shots retrieved", fontsize=10)
    ax1.set_ylabel("Number of JDs", fontsize=10)
    ax1.set_ylim(0, max(ys) + 2)
    style_ax(ax1, title="(a) Few-Shot Retrieval Distribution")

    # ── panel B: attempts distribution ────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    att_counts = {}
    for a in attempts:
        att_counts[a] = att_counts.get(a, 0) + 1
    xs2 = sorted(att_counts.keys())
    ys2 = [att_counts[k] for k in xs2]
    colors2 = [C["green"] if k == 1 else C["orange"] if k == 2 else C["red"]
               for k in xs2]
    ax2.bar(xs2, ys2, color=colors2, width=0.5, zorder=3)
    for x, y in zip(xs2, ys2):
        ax2.text(x, y + 0.15, str(y), ha="center", va="bottom",
                 fontsize=11, fontweight="bold", color=C["dark"])
    ax2.set_xticks(xs2)
    ax2.set_xlabel("Inference attempts", fontsize=10)
    ax2.set_ylabel("Number of JDs", fontsize=10)
    ax2.set_ylim(0, max(ys2) + 2)

    g_patch = mpatches.Patch(color=C["green"],  label="1st attempt")
    o_patch = mpatches.Patch(color=C["orange"], label="2nd attempt")
    r_patch = mpatches.Patch(color=C["red"],    label="3rd+ attempt")
    ax2.legend(handles=[g_patch, o_patch, r_patch], fontsize=8, framealpha=0.9)
    style_ax(ax2, title="(b) Inference Attempts Required")

    # ── panel C: latency per JD (sorted) ──────────────────────────────────
    ax3 = fig.add_subplot(gs[2])
    lat_sorted = sorted(latencies)
    ax3.bar(range(len(lat_sorted)), lat_sorted, color=C["purple"],
            width=0.7, zorder=3, alpha=0.85)
    ax3.axhline(np.mean(latencies), color=C["dark"], linewidth=1.5,
                linestyle="--", label=f"Mean = {np.mean(latencies):.0f}s")
    ax3.set_xlabel("JD rank (sorted by latency)", fontsize=10)
    ax3.set_ylabel("Latency (seconds)", fontsize=10)
    ax3.legend(fontsize=9)
    style_ax(ax3, title="(c) Inference Latency per JD")

    fig.suptitle("Figure 6: Run Diagnostics — Retrieval, Retries, and Latency (20 JDs)",
                 fontsize=13, fontweight="bold", color=C["dark"], y=1.03)
    fig.text(0.5, 0.01,
             "(a) Number of few-shot examples retrieved per JD (0 = zero-shot, relies on rubric only). "
             "(b) Inference attempts needed to produce a valid WeightSchema. "
             "(c) Per-JD latency in seconds, sorted ascending.",
             ha="center", va="bottom", fontsize=8.5, color=C["gray"], style="italic")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 7 — Per-Domain Accuracy
# ══════════════════════════════════════════════════════════════════════════════

def fig7_domain(data: dict) -> plt.Figure:
    dm = data["domain_metrics"]
    DOMAINS = sorted(dm.keys())
    DOMAIN_LABELS = [d.replace("_", " ").title().replace("Mern", "MERN") for d in DOMAINS]

    fig = plt.figure(figsize=(14, 5), facecolor="white")
    fig.subplots_adjust(wspace=0.45, bottom=0.22)
    gs = GridSpec(1, 2, figure=fig)

    # ── Panel (a): overall MAE per domain ─────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    overall_maes = [dm[d]["metrics"]["overall"]["mae"] for d in DOMAINS]
    x = np.arange(len(DOMAINS))
    bars = ax1.bar(x, overall_maes, color=SECTION_COLORS[:len(DOMAINS)], width=0.5, zorder=3)
    for bar, val in zip(bars, overall_maes):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=10,
                 fontweight="bold", color=C["dark"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(DOMAIN_LABELS, rotation=15, ha="right", fontsize=9)
    ax1.set_ylim(0, max(overall_maes) * 1.5)
    # n= annotations
    for xi, d in zip(x, DOMAINS):
        ax1.text(xi, -max(overall_maes) * 0.14, f"n={dm[d]['n']}",
                 ha="center", fontsize=8, color=C["gray"])
    style_ax(ax1, title="(a) Overall MAE per Domain", ylabel="MAE (weight points)")

    # ── Panel (b): MAE heatmap ─────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    matrix = np.array([
        [dm[d]["metrics"][s]["mae"] for d in DOMAINS]
        for s in SECTIONS
    ])
    im = ax2.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0)
    ax2.set_xticks(range(len(DOMAINS)))
    ax2.set_xticklabels(DOMAIN_LABELS, rotation=20, ha="right", fontsize=9)
    ax2.set_yticks(range(len(SECTIONS)))
    ax2.set_yticklabels(LABELS, fontsize=9)
    vmax = matrix.max()
    for i in range(len(SECTIONS)):
        for j in range(len(DOMAINS)):
            ax2.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center",
                     fontsize=8,
                     color="white" if matrix[i, j] > vmax * 0.7 else "black")
    plt.colorbar(im, ax=ax2, label="MAE", fraction=0.046, pad=0.04)
    ax2.set_title("(b) MAE Heatmap (Sections × Domains)", fontsize=11,
                  fontweight="bold", color=C["dark"], pad=10)

    fig.suptitle("Figure 7: Per-Domain Weight Assignment Accuracy",
                 fontsize=13, fontweight="bold", color=C["dark"], y=1.04)
    fig.text(0.5, 0.01,
             "(a) Overall MAE per domain — lower is better. n = test JDs per domain. "
             "(b) Heatmap of MAE per section × domain — darker = higher error.",
             ha="center", va="bottom", fontsize=8.5, color=C["gray"], style="italic")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 8 — Per-Seniority Accuracy
# ══════════════════════════════════════════════════════════════════════════════

def fig8_seniority(data: dict) -> plt.Figure:
    sm = data["seniority_metrics"]
    SENIORITY_ORDER = [s for s in ["entry", "mid", "senior"] if s in sm]

    fig, ax = plt.subplots(figsize=(11, 5), facecolor="white")
    width = 0.13
    x = np.arange(len(SENIORITY_ORDER))

    for k, (sec, lbl, color) in enumerate(zip(SECTIONS, LABELS, SECTION_COLORS)):
        offsets = x + (k - 2) * width
        vals = [sm[s]["metrics"][sec]["mae"] for s in SENIORITY_ORDER]
        ax.bar(offsets, vals, width=width * 0.92, color=color,
               zorder=3, label=lbl, alpha=0.87)

    # Overall MAE line overlay
    overall_maes = [sm[s]["metrics"]["overall"]["mae"] for s in SENIORITY_ORDER]
    ax.plot(x, overall_maes, color=C["dark"], linewidth=2.5, marker="o",
            markersize=7, zorder=5, label="Overall MAE")
    for xi, val in zip(x, overall_maes):
        ax.text(xi, val + 0.013, f"{val:.3f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=C["dark"])

    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in SENIORITY_ORDER], fontsize=12)
    for xi, s in zip(x, SENIORITY_ORDER):
        ax.text(xi, -max(overall_maes) * 0.18, f"n={sm[s]['n']}",
                ha="center", fontsize=8.5, color=C["gray"])

    ax.set_ylim(0, max(overall_maes) * 1.75)
    ax.legend(fontsize=9, framealpha=0.9, ncol=3, loc="upper right")
    style_ax(ax,
             title="Figure 8: Per-Seniority MAE — Grouped by Resume Section",
             ylabel="MAE (weight points)",
             xlabel="Seniority Level")
    fig.text(0.5, 0.01,
             "Each group of bars shows per-section MAE for entry / mid / senior JDs. "
             "The dark line shows overall MAE per seniority level. n = test JDs per level.",
             ha="center", va="bottom", fontsize=8.5, color=C["gray"], style="italic")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 9 — Few-Shot Domain Match Quality
# ══════════════════════════════════════════════════════════════════════════════

def fig9_fewshot(data: dict) -> plt.Figure:
    fq      = data["fewshot_quality"]
    full    = fq["full_match"]
    partial = fq["partial_match"]

    groups      = ["Full Domain Match", "Partial /\nCross-Domain"]
    maes        = [full["overall_mae"] or 0.0, partial["overall_mae"] or 0.0]
    ns          = [full["n"], partial["n"]]
    bar_colors  = [C["green"], C["orange"]]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")
    fig.subplots_adjust(wspace=0.35)

    # ── Left panel: overall MAE comparison ────────────────────────────────────
    x = np.arange(2)
    bars = ax.bar(x, maes, color=bar_colors, width=0.4, zorder=3)
    for bar, val, n in zip(bars, maes, ns):
        if n == 0:
            ax.text(bar.get_x() + bar.get_width() / 2, 0.01,
                    "No cases", ha="center", va="bottom",
                    fontsize=9, color=C["gray"], style="italic")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                    f"{val:.4f}\n(n={n})", ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color=C["dark"])
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=11)
    ax.set_ylim(0, (max(maes) if max(maes) > 0 else 1.0) * 1.65)
    full_patch    = mpatches.Patch(color=C["green"],  label="Full Domain Match")
    partial_patch = mpatches.Patch(color=C["orange"], label="Partial / Cross-Domain")
    ax.legend(handles=[full_patch, partial_patch], fontsize=9, framealpha=0.9)
    style_ax(ax, title="(a) Overall MAE by Few-Shot Match Quality",
             ylabel="Overall MAE (weight points)")

    # ── Right panel: per-section MAE comparison ───────────────────────────────
    fm_section = full.get("per_section_mae", {})
    pm_section = partial.get("per_section_mae", {})
    sec_x      = np.arange(len(SECTIONS))
    w          = 0.28

    fm_vals = [fm_section.get(s) or 0.0 for s in SECTIONS]
    pm_vals = [pm_section.get(s) or 0.0 for s in SECTIONS]

    ax2.bar(sec_x - w / 2, fm_vals, width=w, color=C["green"],  alpha=0.87, zorder=3, label="Full Match")
    ax2.bar(sec_x + w / 2, pm_vals, width=w, color=C["orange"], alpha=0.87, zorder=3, label="Partial Match")
    ax2.set_xticks(sec_x)
    ax2.set_xticklabels(LABELS, fontsize=10)
    ax2.set_ylim(0, max(max(fm_vals), max(pm_vals)) * 1.55)
    ax2.legend(fontsize=9, framealpha=0.9)
    style_ax(ax2, title="(b) Per-Section MAE: Full vs Partial Match",
             ylabel="MAE (weight points)")

    fig.suptitle("Figure 9: Impact of Few-Shot Domain Match on Weight Assignment Accuracy",
                 fontsize=13, fontweight="bold", color=C["dark"], y=1.03)
    fig.text(0.5, 0.01,
             "Full Domain Match: all retrieved few-shots share the test JD's domain. "
             "Partial/Cross-Domain: at least one few-shot is from a different domain. "
             "Lower MAE = more accurate weight assignment.",
             ha="center", va="bottom", fontsize=8.5, color=C["gray"], style="italic")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, default=None,
                        help="Path to a specific results JSON (default: latest)")
    args = parser.parse_args()

    data = load_latest(args.file)
    meta = data["metadata"]
    n    = meta["successful"]

    if n < 3:
        print(f"WARNING: Only {n} successful JDs — Pearson r may be unreliable.")

    # Figures 7-9 require the enriched JSON from the updated evaluate script
    has_extended = all(k in data for k in ("domain_metrics", "seniority_metrics", "fewshot_quality"))
    if not has_extended:
        print("WARNING: domain_metrics / seniority_metrics / fewshot_quality not found.")
        print("         Figures 7-9 will be skipped. Re-run evaluate_weight_agent.py to get them.")

    print(f"  Generating thesis figures for {n} JDs...")

    figures = [
        ("fig1_metrics_table",  fig1_metrics_table(data)),
        ("fig2_mae",            fig2_mae(data)),
        ("fig3_bias",           fig3_bias(data)),
        ("fig4_pearson",        fig4_pearson(data)),
        ("fig5_scatter",        fig5_scatter(data)),
        ("fig6_diagnostics",    fig6_diagnostics(data)),
    ]
    if has_extended:
        figures += [
            ("fig7_domain",    fig7_domain(data)),
            ("fig8_seniority", fig8_seniority(data)),
            ("fig9_fewshot",   fig9_fewshot(data)),
        ]

    # Save individual files
    for name, fig in figures:
        png, pdf = save(fig, name)
        print(f"  Saved: {png.name}  +  {pdf.name}")
        plt.close(fig)

    # Save combined multi-page PDF
    combined_pdf = OUT_DIR / "thesis_weight_evaluation_all_figures.pdf"
    data2 = load_latest(args.file)   # reload (figures were closed)
    fig_list = [
        fig1_metrics_table(data2),
        fig2_mae(data2),
        fig3_bias(data2),
        fig4_pearson(data2),
        fig5_scatter(data2),
        fig6_diagnostics(data2),
    ]
    if has_extended:
        fig_list += [
            fig7_domain(data2),
            fig8_seniority(data2),
            fig9_fewshot(data2),
        ]
    with PdfPages(combined_pdf) as pdf:
        for fig in fig_list:
            pdf.savefig(fig, bbox_inches="tight", facecolor="white")
            plt.close(fig)
    print(f"\n  Combined PDF: {combined_pdf.name}")
    print(f"  All figures saved to: {OUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
