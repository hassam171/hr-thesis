"""
Thesis Figure Generator — Full Weight Assignment Evaluation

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
BASE_DIR  = Path(__file__).resolve().parents[3]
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
    # Prefer new naming (weight_eval_*fewshot*), fall back to old naming
    files = sorted(EVAL_DIR.glob("weight_eval_*fewshot*.json"), reverse=True)
    if not files:
        files = sorted(EVAL_DIR.glob("results_*.json"), reverse=True)
    if not files:
        print("ERROR: No fewshot eval JSON found in", EVAL_DIR)
        sys.exit(1)
    print(f"  Few-shot file  : {files[0].name}")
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

    fig.suptitle(f"Table: Weight Assignment Agent — Evaluation Metrics ({data['metadata']['test_set_size']} JDs)",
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
             f"and human ground-truth weights across all {data['metadata']['test_set_size']} test JDs. "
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

    fig.suptitle(f"Figure 5: Predicted vs Ground-Truth Weights — Scatter Plots ({data['metadata']['test_set_size']} JDs)",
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

    fig.suptitle(f"Figure 6: Run Diagnostics — Retrieval, Retries, and Latency ({data['metadata']['test_set_size']} JDs)",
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
# FIGURE 10 — Zero-Shot vs Few-Shot Ablation
# ══════════════════════════════════════════════════════════════════════════════

def fig10_zeroshot(fewshot_data: dict, zeroshot_data: dict) -> plt.Figure:
    """Compare few-shot vs zero-shot MAE per section and overall."""
    fs_metrics = fewshot_data["metrics"]
    zs_metrics = zeroshot_data["metrics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor="white")
    fig.subplots_adjust(wspace=0.35)

    # ── Panel (a): per-section MAE comparison ────────────────────────────────
    x   = np.arange(len(SECTIONS))
    w   = 0.3
    fs_vals = [fs_metrics[s]["mae"] for s in SECTIONS]
    zs_vals = [zs_metrics[s]["mae"] for s in SECTIONS]

    ax1.bar(x - w/2, fs_vals, width=w, color=C["blue"],   alpha=0.87, zorder=3, label="Few-Shot (RAG)")
    ax1.bar(x + w/2, zs_vals, width=w, color=C["orange"], alpha=0.87, zorder=3, label="Zero-Shot (rubric only)")

    for xi, fv, zv in zip(x, fs_vals, zs_vals):
        ax1.text(xi - w/2, fv + 0.008, f"{fv:.3f}", ha="center", va="bottom", fontsize=8, color=C["dark"])
        ax1.text(xi + w/2, zv + 0.008, f"{zv:.3f}", ha="center", va="bottom", fontsize=8, color=C["dark"])

    ax1.set_xticks(x)
    ax1.set_xticklabels(LABELS, fontsize=10)
    ax1.set_ylim(0, max(max(fs_vals), max(zs_vals)) * 1.5)
    ax1.legend(fontsize=9, framealpha=0.9)
    style_ax(ax1, title="(a) Per-Section MAE: Few-Shot vs Zero-Shot", ylabel="MAE (weight points)")

    # ── Panel (b): overall MAE + improvement bar ──────────────────────────────
    fs_overall = fs_metrics["overall"]["mae"]
    zs_overall = zs_metrics["overall"]["mae"]
    improvement_pct = round((zs_overall - fs_overall) / zs_overall * 100, 1)

    bars = ax2.bar(["Few-Shot\n(RAG)", "Zero-Shot\n(rubric only)"],
                   [fs_overall, zs_overall],
                   color=[C["blue"], C["orange"]], width=0.4, zorder=3)
    for bar, val in zip(bars, [fs_overall, zs_overall]):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=12,
                 fontweight="bold", color=C["dark"])

    # Improvement annotation
    ax2.annotate(
        f"{improvement_pct:+.1f}% MAE\nreduction\nwith RAG",
        xy=(0, fs_overall), xytext=(0.5, (fs_overall + zs_overall) / 2),
        fontsize=10, color=C["green"], fontweight="bold",
        ha="center", va="center",
        arrowprops=dict(arrowstyle="-", color=C["green"], lw=1.5),
    )
    ax2.set_ylim(0, max(fs_overall, zs_overall) * 1.6)
    style_ax(ax2, title="(b) Overall MAE Comparison", ylabel="Overall MAE (weight points)")

    fs_n = fewshot_data["metadata"]["successful"]
    zs_n = zeroshot_data["metadata"]["successful"]
    fig.suptitle("Figure 10: Zero-Shot Ablation — Does Retrieval-Augmented Few-Shot Help?",
                 fontsize=13, fontweight="bold", color=C["dark"], y=1.03)
    fig.text(0.5, 0.01,
             f"Few-Shot (RAG): n={fs_n} JDs, uses ChromaDB-retrieved examples as calibration. "
             f"Zero-Shot: n={zs_n} JDs, rubric-only prompt with no examples. "
             "Lower MAE = more accurate weight assignment.",
             ha="center", va="bottom", fontsize=8.5, color=C["gray"], style="italic")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 11 — Unseen LinkedIn JD Validation
# ══════════════════════════════════════════════════════════════════════════════

def fig11_unseen(unseen_data: dict) -> plt.Figure:
    """Predicted vs ground truth for each unseen JD, plus per-section error bars."""
    run_log    = [r for r in unseen_data["run_log"] if r["status"] == "ok"]
    if not run_log:
        fig, ax = plt.subplots(figsize=(8, 4), facecolor="white")
        ax.text(0.5, 0.5, "No successful unseen JD results", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color=C["gray"])
        return fig

    n_jds = len(run_log)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="white")
    fig.subplots_adjust(wspace=0.38)

    # ── Panel (a): grouped bars — predicted vs GT per section per JD ─────────
    ax = axes[0]
    jd_labels = [f"{r['unseen_id']}\n{r['company']}" for r in run_log]
    x = np.arange(len(SECTIONS))
    bar_w = 0.18
    jd_colors = [C["blue"], C["green"], C["orange"]][:n_jds]

    for ji, (r, color, jlbl) in enumerate(zip(run_log, jd_colors, jd_labels)):
        pred_vals = [r["predicted"][s]    for s in SECTIONS]
        gt_vals   = [r["ground_truth"][s] for s in SECTIONS]
        offset = (ji - (n_jds-1)/2) * bar_w
        bars = ax.bar(x + offset, pred_vals, width=bar_w*0.85, color=color,
                      alpha=0.85, zorder=3, label=f"{r['unseen_id']} predicted")
        # GT as horizontal tick marks
        for xi, gv in zip(x + offset, gt_vals):
            ax.plot([xi - bar_w*0.4, xi + bar_w*0.4], [gv, gv],
                    color="black", linewidth=2, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=10)
    ax.set_ylim(0, 6.0)
    ax.legend(fontsize=8, framealpha=0.9, loc="upper right")
    # GT legend proxy
    from matplotlib.lines import Line2D
    gt_line = Line2D([0], [0], color="black", linewidth=2, label="Ground truth")
    handles, lbls = ax.get_legend_handles_labels()
    ax.legend(handles + [gt_line], lbls + ["Ground truth"], fontsize=8,
              framealpha=0.9, loc="upper right")
    style_ax(ax, title="(a) Predicted vs Ground Truth per Section",
             ylabel="Weight")

    # ── Panel (b): MAE per JD + per-section error heatmap ────────────────────
    ax2 = axes[1]
    # Build error matrix: rows=sections, cols=JDs
    matrix = np.array([
        [r["section_errors"][s] for r in run_log]
        for s in SECTIONS
    ])
    jd_short = [r["unseen_id"] for r in run_log]
    im = ax2.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax2.set_xticks(range(n_jds))
    ax2.set_xticklabels(jd_short, fontsize=10)
    ax2.set_yticks(range(len(SECTIONS)))
    ax2.set_yticklabels(LABELS, fontsize=9)
    for i in range(len(SECTIONS)):
        for j in range(n_jds):
            ax2.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center",
                     fontsize=9, color="black")
    plt.colorbar(im, ax=ax2, label="Error (pred - GT)", fraction=0.08, pad=0.04)
    # MAE annotation below each JD
    for j, r in enumerate(run_log):
        ax2.text(j, len(SECTIONS) - 0.05, f"MAE={r['overall_mae']:.3f}",
                 ha="center", va="bottom", fontsize=7.5,
                 color=C["dark"], transform=ax2.get_xaxis_transform())
    ax2.set_title("(b) Section Error Heatmap (pred - GT)", fontsize=11,
                  fontweight="bold", color=C["dark"], pad=10)

    avg_mae = unseen_data.get("avg_mae", "N/A")
    fig.suptitle("Figure 11: Real-World Validation — 3 Unseen LinkedIn JDs",
                 fontsize=13, fontweight="bold", color=C["dark"], y=1.03)
    fig.text(0.5, 0.01,
             "(a) Bars = agent predicted weights; black lines = human ground-truth weights. "
             "(b) Signed error per section (blue = under-assignment, red = over-assignment). "
             f"Average MAE across 3 unseen JDs: {avg_mae}.",
             ha="center", va="bottom", fontsize=8.5, color=C["gray"], style="italic")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 12 — Confidence vs MAE Analysis
# ══════════════════════════════════════════════════════════════════════════════

def fig12_confidence_mae(data: dict) -> plt.Figure:
    """
    Two panels:
      (a) Scatter — per-JD confidence vs overall MAE with confidence level bands
      (b) Bar — average MAE grouped by confidence level (tests the hypothesis)
    """
    run_log = [r for r in data["run_log"] if r["status"] == "ok"
               and "confidence" in r]
    if not run_log:
        fig, ax = plt.subplots(figsize=(8, 4), facecolor="white")
        ax.text(0.5, 0.5, "No confidence data in results", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color=C["gray"])
        return fig

    confidences = [r["confidence"] for r in run_log]
    maes = [float(np.mean([abs(r["predicted"][s] - r["ground_truth"][s])
                           for s in SECTIONS])) for r in run_log]
    levels = [r.get("confidence_level", "unknown") for r in run_log]

    level_colors = {
        "very_high": C["green"],
        "high":      C["blue"],
        "medium":    C["orange"],
        "low":       "#F59E0B",
        "very_low":  C["red"],
        "unknown":   C["gray"],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor="white")
    fig.subplots_adjust(wspace=0.38)

    # Panel (a): scatter confidence vs MAE
    for conf, mae, lvl in zip(confidences, maes, levels):
        ax1.scatter(conf, mae, color=level_colors.get(lvl, C["gray"]),
                    s=70, alpha=0.85, zorder=3)

    # trend line
    if len(confidences) > 2:
        z = np.polyfit(confidences, maes, 1)
        p = np.poly1d(z)
        xs = np.linspace(min(confidences), max(confidences), 100)
        ax1.plot(xs, p(xs), color=C["gray"], linewidth=1.5,
                 linestyle="--", alpha=0.7, label="Trend")

    # legend patches
    import matplotlib.patches as mpatches
    patches = [mpatches.Patch(color=v, label=k.replace("_", " ").title())
               for k, v in level_colors.items() if k in set(levels)]
    ax1.legend(handles=patches, fontsize=8, framealpha=0.9)
    style_ax(ax1, title="(a) Confidence Score vs MAE per JD",
             xlabel="Confidence Score", ylabel="Overall MAE (weight points)")

    # Panel (b): avg MAE per confidence level
    level_order = ["very_high", "high", "medium", "low", "very_low"]
    from collections import defaultdict
    level_maes: dict[str, list] = defaultdict(list)
    for conf, mae, lvl in zip(confidences, maes, levels):
        level_maes[lvl].append(mae)

    present = [l for l in level_order if l in level_maes]
    avg_maes = [float(np.mean(level_maes[l])) for l in present]
    ns       = [len(level_maes[l]) for l in present]
    colors   = [level_colors[l] for l in present]
    bar_lbls = [l.replace("_", "\n").title() for l in present]

    bars = ax2.bar(bar_lbls, avg_maes, color=colors, alpha=0.87, zorder=3)
    for bar, val, n in zip(bars, avg_maes, ns):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                 f"{val:.4f}\n(n={n})", ha="center", va="bottom",
                 fontsize=10, fontweight="bold", color=C["dark"])
    ax2.set_ylim(0, max(avg_maes) * 1.6 if avg_maes else 1.0)
    style_ax(ax2, title="(b) Average MAE per Confidence Level",
             xlabel="Confidence Level", ylabel="Average MAE (weight points)")

    fig.suptitle("Figure 12: Confidence Score Analysis — Does Higher Confidence Mean Lower Error?",
                 fontsize=13, fontweight="bold", color=C["dark"], y=1.03)
    fig.text(0.5, 0.01,
             "(a) Each point = one JD; colour = confidence band; dashed = linear trend. "
             "(b) Lower MAE for higher confidence bands confirms the scoring is calibrated. "
             "Confidence signals: retrieval quantity (S1), attempts penalty (S2), "
             "distance (S3), cohesion (S4).",
             ha="center", va="bottom", fontsize=8.5, color=C["gray"], style="italic")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 13 — Consistency Analysis
# ══════════════════════════════════════════════════════════════════════════════

def fig13_consistency(consistency_data: dict) -> plt.Figure:
    """
    Two panels:
      (a) Heatmap — per-section std deviation for each JD
      (b) Bar — distribution of max_spread across JDs + pass/fail threshold line
    """
    results = [r for r in consistency_data["results"] if r["status"] == "ok"]
    if not results:
        fig, ax = plt.subplots(figsize=(8, 4), facecolor="white")
        ax.text(0.5, 0.5, "No consistency data available", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color=C["gray"])
        return fig

    agg   = consistency_data.get("aggregate", {})
    meta  = consistency_data.get("metadata", {})
    n_runs = meta.get("n_runs", 3)
    threshold = consistency_data.get("metadata", {}).get("consistency_threshold",
                consistency_data.get("aggregate", {}).get("consistency_threshold", 0.10))

    # Sort by max_spread descending so worst JDs are on top of heatmap
    results_sorted = sorted(results, key=lambda r: r["max_spread"], reverse=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, max(5, len(results) * 0.35 + 2)),
                                    facecolor="white")
    fig.subplots_adjust(wspace=0.42)

    # Panel (a): heatmap of std per section per JD
    matrix = np.array([
        [r["std_per_section"][s] for s in SECTIONS]
        for r in results_sorted
    ])
    jd_labels = [f"{r['jd_id']}" for r in results_sorted]

    im = ax1.imshow(matrix.T, aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.30)
    ax1.set_xticks(range(len(results_sorted)))
    ax1.set_xticklabels(jd_labels, rotation=45, ha="right", fontsize=7)
    ax1.set_yticks(range(len(SECTIONS)))
    ax1.set_yticklabels(LABELS, fontsize=9)

    for si in range(len(SECTIONS)):
        for ji in range(len(results_sorted)):
            val = matrix[ji, si]
            color = "white" if val > 0.15 else C["dark"]
            ax1.text(ji, si, f"{val:.3f}", ha="center", va="center",
                     fontsize=6.5, color=color)

    plt.colorbar(im, ax=ax1, label="Std Dev (weight points)", fraction=0.06, pad=0.02)
    ax1.set_title("(a) Per-Section Std Dev Across Runs\n(sorted by max_spread ↓)",
                  fontsize=10, fontweight="bold", color=C["dark"], pad=8)

    # Panel (b): bar chart of max_spread per JD + threshold line
    max_spreads = [r["max_spread"] for r in results]
    jd_ids      = [r["jd_id"] for r in results]
    bar_colors  = [C["green"] if v < threshold else C["red"] for v in max_spreads]

    y_pos = np.arange(len(results))
    ax2.barh(y_pos, max_spreads, color=bar_colors, alpha=0.87, zorder=3)
    ax2.axvline(threshold, color=C["orange"], linestyle="--", linewidth=1.5,
                label=f"Threshold = {threshold}", zorder=4)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(jd_ids, fontsize=7)
    ax2.invert_yaxis()
    ax2.legend(fontsize=9, framealpha=0.9)

    # Count consistent
    consistent_n = sum(1 for v in max_spreads if v < threshold)
    consistent_pct = agg.get("consistent_pct", round(100.0 * consistent_n / len(results), 1))
    ax2.set_title(
        f"(b) Max-Section Std Dev per JD\n"
        f"Consistent (green): {consistent_n}/{len(results)} ({consistent_pct}%)",
        fontsize=10, fontweight="bold", color=C["dark"], pad=8,
    )
    style_ax(ax2, xlabel="Max Std Dev across sections")
    ax2.set_facecolor("white")
    ax2.grid(axis="x", color=C["grid"], linewidth=0.7, zorder=0)

    avg_std = agg.get("avg_max_spread", round(float(np.mean(max_spreads)), 4))
    fig.suptitle(
        f"Figure 13: Output Consistency — {len(results)} JDs × {n_runs} Runs "
        f"(Temperature = 0.0)",
        fontsize=13, fontweight="bold", color=C["dark"], y=1.03,
    )
    fig.text(0.5, 0.01,
             f"Each JD ran {n_runs} times with identical inputs. "
             f"Green = consistent (max std < {threshold}). "
             f"Red = variable output. "
             f"Average max-section std: {avg_std:.4f}. "
             "Temperature=0.0 should yield deterministic outputs.",
             ha="center", va="bottom", fontsize=8.5, color=C["gray"], style="italic")
    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def load_latest_zeroshot() -> dict | None:
    """Load the latest zero-shot results JSON, or None if not found."""
    files = sorted(EVAL_DIR.glob("weight_eval_*zeroshot*.json"), reverse=True)
    if not files:
        return None
    print(f"  Zero-shot file : {files[0].name}")
    with open(files[0], encoding="utf-8") as f:
        return json.load(f)


def load_latest_unseen() -> dict | None:
    """Load the latest unseen JD evaluation JSON, or None if not found."""
    unseen_dir = EVAL_DIR / "unseen_jd_samples"
    files = sorted(unseen_dir.glob("unseen_eval_*.json"), reverse=True)
    if not files:
        return None
    print(f"  Unseen JD file : {files[0].name}")
    with open(files[0], encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser()
    parser.add_argument("--file",        type=Path, default=None,
                        help="Path to few-shot results JSON (default: latest fewshot)")
    parser.add_argument("--zeroshot",    type=Path, default=None,
                        help="Path to zero-shot results JSON (default: latest zeroshot)")
    parser.add_argument("--unseen",      type=Path, default=None,
                        help="Path to unseen JD eval JSON (default: latest unseen_eval)")
    parser.add_argument("--consistency", type=Path, default=None,
                        help="Path to consistency JSON (default: latest consistency_*.json)")
    args = parser.parse_args()

    # Load few-shot results (primary)
    data = load_latest(args.file)
    meta = data["metadata"]
    n    = meta["successful"]

    if n < 3:
        print(f"WARNING: Only {n} successful JDs — Pearson r may be unreliable.")

    has_extended = all(k in data for k in ("domain_metrics", "seniority_metrics", "fewshot_quality"))
    if not has_extended:
        print("WARNING: domain_metrics/seniority_metrics/fewshot_quality missing — Figs 7-9 skipped.")

    # Load optional zero-shot + unseen + consistency results
    zs_data     = load_latest_zeroshot() if args.zeroshot    is None else json.load(open(args.zeroshot))
    unseen_data = load_latest_unseen()   if args.unseen      is None else json.load(open(args.unseen))

    # Consistency: auto-detect latest consistency_*.json
    if args.consistency:
        consistency_data = json.load(open(args.consistency))
    else:
        c_files = sorted(EVAL_DIR.glob("consistency_*.json"), reverse=True)
        consistency_data = json.load(open(c_files[0])) if c_files else None
        if consistency_data:
            print(f"  Consistency    : {c_files[0].name}")

    if zs_data:
        print(f"  Zero-shot      : {zs_data['metadata']['successful']} JDs")
    else:
        print("  Zero-shot      : not found — Fig 10 skipped")
    if unseen_data:
        print(f"  Unseen JDs     : {unseen_data['metadata']['successful']} JDs")
    else:
        print("  Unseen JDs     : not found — Fig 11 skipped")
    if consistency_data:
        agg = consistency_data.get("aggregate", {})
        print(f"  Consistency    : {agg.get('consistent_count','?')}/{consistency_data['metadata']['n_jds']} consistent")
    else:
        print("  Consistency    : not found — Fig 13 skipped")

    print(f"\n  Generating thesis figures for {n} JDs...")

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
    if zs_data:
        figures.append(("fig10_zeroshot", fig10_zeroshot(data, zs_data)))
    if unseen_data:
        figures.append(("fig11_unseen",   fig11_unseen(unseen_data)))
    if data.get("run_log") and any("confidence" in r for r in data["run_log"] if r.get("status") == "ok"):
        figures.append(("fig12_confidence_mae", fig12_confidence_mae(data)))
    if consistency_data:
        figures.append(("fig13_consistency", fig13_consistency(consistency_data)))

    # Save individual files
    for name, fig in figures:
        png, pdf = save(fig, name)
        print(f"  Saved: {png.name}  +  {pdf.name}")
        plt.close(fig)

    # Save combined multi-page PDF
    combined_pdf = OUT_DIR / "thesis_weight_evaluation_all_figures.pdf"

    fig_list = [
        fig1_metrics_table(data), fig2_mae(data), fig3_bias(data),
        fig4_pearson(data), fig5_scatter(data), fig6_diagnostics(data),
    ]
    if has_extended:
        fig_list += [fig7_domain(data), fig8_seniority(data), fig9_fewshot(data)]
    if zs_data:
        fig_list.append(fig10_zeroshot(data, zs_data))
    if unseen_data:
        fig_list.append(fig11_unseen(unseen_data))
    if data.get("run_log") and any("confidence" in r for r in data["run_log"] if r.get("status") == "ok"):
        fig_list.append(fig12_confidence_mae(data))
    if consistency_data:
        fig_list.append(fig13_consistency(consistency_data))

    with PdfPages(combined_pdf) as pdf:
        for fig in fig_list:
            pdf.savefig(fig, bbox_inches="tight", facecolor="white")
            plt.close(fig)
    print(f"\n  Combined PDF: {combined_pdf.name}")
    print(f"  All figures saved to: {OUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
