"""
Thesis Figure Generator — Weight Assignment Agent

Creates a professional figure showing the agent's weight assignment result
for a single JD. Saved as PNG (300 dpi) and PDF for thesis inclusion.

Usage:
    python scripts/visualize_weight_result.py

Author: Hassam Kafeel
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── result data (Data Analyst II @ Motive) ──────────────────────────────────
JD_TITLE   = "Data Analyst II"
JD_COMPANY = "Motive"
JD_TYPE    = "Mid-Level, Analytics / Business Intelligence"

SECTIONS = ["basic_info", "skills", "experience", "education", "self_evaluation"]
LABELS   = ["Basic Info", "Skills", "Experience", "Education", "Self-Evaluation"]

PREDICTED  = {"basic_info": 1.0, "skills": 3.5, "experience": 4.0,
              "education": 1.0, "self_evaluation": 0.5}

# Allowed ranges per WeightSchema
RANGES = {
    "basic_info":      (0.5, 1.5),
    "skills":          (2.0, 4.0),
    "experience":      (2.0, 5.0),
    "education":       (1.0, 3.0),
    "self_evaluation": (0.5, 1.5),
}

# Few-shots used
FEW_SHOTS = [
    ("jd_011", "Mid-Level Python Developer",  "mid",    "python", 1.021),
    ("jd_013", "Senior Python Engineer",       "senior", "python", 1.033),
]
ATTEMPTS  = 1
LATENCY_S = 130.7

OUT_DIR = Path(__file__).resolve().parent.parent / "evaluations" / "weight_assignment" / "unseen_jd_samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── colour palette ───────────────────────────────────────────────────────────
COLORS = {
    "bar":       "#2563EB",   # blue
    "range_bg":  "#DBEAFE",   # light blue
    "text":      "#1E3A5F",
    "accent":    "#10B981",   # green
    "grid":      "#E5E7EB",
}

# ── build figure ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(12, 8), facecolor="white")
fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.32)

ax = fig.add_subplot(111)
ax.set_facecolor("white")

pred_vals = [PREDICTED[s] for s in SECTIONS]
x = np.arange(len(SECTIONS))
bar_width = 0.45

# Draw allowed range bands
for i, sec in enumerate(SECTIONS):
    lo, hi = RANGES[sec]
    ax.bar(i, hi - lo, bottom=lo, width=bar_width + 0.25,
           color=COLORS["range_bg"], alpha=0.6, zorder=1)
    # range label above band
    ax.text(i, hi + 0.08, f"[{lo}–{hi}]", ha="center", va="bottom",
            fontsize=8, color="#6B7280")

# Main bars
bars = ax.bar(x, pred_vals, width=bar_width, color=COLORS["bar"],
              zorder=3, linewidth=0)

# Value labels on bars
for bar, val in zip(bars, pred_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.07,
            f"{val:.1f}", ha="center", va="bottom",
            fontsize=12, fontweight="bold", color=COLORS["text"])

# Axes
ax.set_xticks(x)
ax.set_xticklabels(LABELS, fontsize=11, color=COLORS["text"])
ax.set_ylabel("Weight (out of 10)", fontsize=11, color=COLORS["text"])
ax.set_ylim(0, 5.8)
ax.yaxis.set_tick_params(labelcolor=COLORS["text"])
ax.set_yticks([0, 1, 2, 3, 4, 5])
ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8, zorder=0)
for spine in ax.spines.values():
    spine.set_visible(False)

# Total annotation
total = sum(pred_vals)
ax.axhline(y=0, color="#9CA3AF", linewidth=0.8)

# ── title block ──────────────────────────────────────────────────────────────
fig.text(0.5, 0.96,
         "Weight Assignment Agent — Resume Section Weights",
         ha="center", va="top", fontsize=15, fontweight="bold",
         color=COLORS["text"])
fig.text(0.5, 0.915,
         f"JD: {JD_TITLE} | {JD_COMPANY} | {JD_TYPE}",
         ha="center", va="top", fontsize=11, color="#4B5563")

# ── metadata panel (bottom) ──────────────────────────────────────────────────
meta_y = 0.26
fig.text(0.08, meta_y, "Retrieval & Inference Metadata", fontsize=10,
         fontweight="bold", color=COLORS["text"])

# Few-shots table
col_x = [0.08, 0.18, 0.40, 0.56, 0.66, 0.77]
headers = ["#", "JD ID", "Role Title", "Seniority", "Domain", "L2 Dist"]
for cx, h in zip(col_x, headers):
    fig.text(cx, meta_y - 0.03, h, fontsize=8.5, fontweight="bold",
             color="#6B7280")
for row_i, (jd_id, title, sen, dom, dist) in enumerate(FEW_SHOTS):
    ry = meta_y - 0.06 - row_i * 0.04
    for cx, val in zip(col_x, [str(row_i+1), jd_id, title, sen, dom, f"{dist:.3f}"]):
        fig.text(cx, ry, val, fontsize=8.5, color=COLORS["text"])

# Summary stats
sx = 0.08
sy = meta_y - 0.17
stats = [
    ("Few-shots used",   f"{len(FEW_SHOTS)}"),
    ("Inference attempts", f"{ATTEMPTS}"),
    ("Latency",          f"{LATENCY_S:.1f}s"),
    ("Total weight",     f"{total:.1f} / 10.0"),
    ("Model",            "llama3:8b (Ollama)"),
    ("Threshold",        "L2 <= 1.1"),
]
for i, (k, v) in enumerate(stats):
    fig.text(sx + i * 0.155, sy, f"{k}: ", fontsize=8.5,
             fontweight="bold", color="#6B7280")
    fig.text(sx + i * 0.155, sy - 0.03, v, fontsize=9,
             color=COLORS["text"])

# Legend
range_patch = mpatches.Patch(color=COLORS["range_bg"], alpha=0.8,
                              label="Allowed weight range")
bar_patch   = mpatches.Patch(color=COLORS["bar"], label="Assigned weight")
ax.legend(handles=[range_patch, bar_patch], loc="upper right",
          fontsize=9, framealpha=0.9)

# Caption
caption = (
    "Figure: Weight Assignment Agent output for a real-world Data Analyst II JD (Motive, 2024). "
    "Blue bars = assigned weights; shaded bands = allowed ranges per WeightSchema. "
    "No domain-matched few-shots retrieved (Data Analytics not in training domains); "
    "two adjacent Python developer JDs (L2 ≈ 1.02–1.03) used as calibration. "
    "Result: high weight on Experience (4.0) and Skills (3.5), reflecting a mid-level "
    "technical role with mandatory SQL/Tableau requirements. Total = 10.0. Attempt 1/5."
)
fig.text(0.5, 0.02, caption,
         ha="center", va="bottom", fontsize=8, color="#4B5563",
         style="italic", linespacing=1.4)

# ── save ─────────────────────────────────────────────────────────────────────
png_path = OUT_DIR / "unseen_jd_01_data_analyst_motive.png"
pdf_path = OUT_DIR / "unseen_jd_01_data_analyst_motive.pdf"

fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")

print(f"Saved PNG : {png_path}")
print(f"Saved PDF : {pdf_path}")
