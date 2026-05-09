"""
Generate evaluation figures for pipeline report.
Saves all PNGs to docs/pipeline_report/figures/

Figures produced:
  fig1_mae_comparison.png          — MAE standalone vs pipeline per agent
  fig2_score_scatter.png           — GT vs predicted score scatter (standalone + pipeline)
  fig3_fitlevel_confusion.png      — Fit-level confusion matrix heatmap
  fig4_weight_section_accuracy.png — Weight MAE per section (standalone vs pipeline)
  fig5_bias_fairness.png           — Fairness score per batch
  fig6_explain_rubric.png          — D1-D4 bar chart with pass/fail breakdown
  fig7_extraction_metrics.png      — Extraction metrics standalone vs pipeline subset
  fig8_score_distribution.png      — GT vs pipeline score distribution (violin)

Author: Hassam Kafeel
"""

from __future__ import annotations
import json, sys, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

ROOT    = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "docs" / "pipeline_report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── style ─────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.15)
BLUE   = "#2563EB"
ORANGE = "#EA580C"
GREEN  = "#16A34A"
RED    = "#DC2626"
GRAY   = "#6B7280"
PALETTE = [BLUE, ORANGE]

# ── load data ─────────────────────────────────────────────────────────────────
pipe = json.loads((ROOT/"evaluations/pipeline/results/pipeline_eval_final_55pairs_20260420_224805.json").read_text(encoding="utf-8"))
bad_ids = set(pipe["clean_metrics"]["excluded_pair_ids"])
p1  = pipe["phase1_scoring"]
p2  = pipe["phase2_bias"]
p3  = pipe["phase3_explain"]
ok51 = [r for r in p1 if r["pair_id"] not in bad_ids and r["status"]=="OK"]

sa_file = sorted(glob.glob(str(ROOT/"evaluations/scoring/results/scoring_eval_55pairs_few_shot*.json")), reverse=True)[0]
sa = json.loads(open(sa_file, encoding="utf-8").read())
sa_pairs = sa.get("per_pair", [])

wt_file = sorted(glob.glob(str(ROOT/"evaluations/weight_assignment/results/weight_eval_50of50jd_combined*.json")), reverse=True)[0]
wt = json.loads(open(wt_file, encoding="utf-8").read())

def save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 1 — MAE Comparison: Standalone vs Pipeline
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 5))

agents   = ["Weight Agent\n(Overall)", "Scoring Agent\n(Overall)"]
sa_maes  = [0.355, 0.862]
pip_maes = [0.353, 1.259]

x   = np.arange(len(agents))
w   = 0.32
b1  = ax.bar(x - w/2, sa_maes,  w, label="Standalone", color=BLUE,   zorder=3)
b2  = ax.bar(x + w/2, pip_maes, w, label="Pipeline",   color=ORANGE, zorder=3)

for bar in [*b1, *b2]:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

ax.set_xticks(x); ax.set_xticklabels(agents, fontsize=12)
ax.set_ylabel("Mean Absolute Error (MAE)", fontsize=12)
ax.set_title("Figure 1 — Scoring & Weight MAE: Standalone vs Pipeline", fontsize=13, fontweight="bold")
ax.set_ylim(0, 1.6)
ax.legend(fontsize=11)
ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
save(fig, "fig1_mae_comparison.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 2 — GT vs Predicted Score Scatter
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

# Standalone
sa_gt   = [p["gt_overall"]   for p in sa_pairs if p.get("gt_overall")   is not None]
sa_pred = [p["pred_overall"] for p in sa_pairs if p.get("pred_overall") is not None]

for ax, gt_vals, pred_vals, color, title, r_val, mae_val in [
    (axes[0], sa_gt,  sa_pred,
     BLUE, "Standalone Scoring Agent\n(n=55, Few-Shot)",  0.897, 0.862),
    (axes[1], [r["gt_overall"] for r in ok51], [r["pred_overall"] for r in ok51],
     ORANGE, "Pipeline Scoring Agent\n(n=51 clean pairs)", 0.767, 1.259),
]:
    ax.scatter(gt_vals, pred_vals, color=color, alpha=0.72, s=55, zorder=3)
    lims = [0, 10.5]
    ax.plot(lims, lims, "k--", lw=1.2, alpha=0.5, label="Perfect prediction")
    # Regression line
    m, b = np.polyfit(gt_vals, pred_vals, 1)
    xs = np.linspace(min(gt_vals), max(gt_vals), 100)
    ax.plot(xs, m*xs+b, color=color, lw=2, label=f"Fit (r={r_val})")
    ax.set_xlim(0, 10.5); ax.set_ylim(0, 10.5)
    ax.set_xlabel("Ground Truth Score", fontsize=11)
    ax.set_ylabel("Predicted Score", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.text(0.05, 0.93, f"r = {r_val}  |  MAE = {mae_val}", transform=ax.transAxes,
            fontsize=10, color="black",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=color, lw=1.5))
    ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)

fig.suptitle("Figure 2 — Predicted vs Ground Truth Scores", fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()
save(fig, "fig2_score_scatter.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 3 — Fit-Level Confusion Matrix
# ══════════════════════════════════════════════════════════════════════════════
levels = ["Poor Fit", "Weak Fit", "Moderate Fit", "Good Fit", "Excellent Fit"]
n = len(levels)
matrix = np.zeros((n, n), dtype=int)
for r in ok51:
    if r["gt_fit"] in levels and r["pred_fit"] in levels:
        i = levels.index(r["gt_fit"])
        j = levels.index(r["pred_fit"])
        matrix[i][j] += 1

fig, ax = plt.subplots(figsize=(8, 6.5))
mask_diag = np.zeros_like(matrix, dtype=bool)

im = ax.imshow(matrix, cmap="Blues", aspect="auto")
for i in range(n):
    for j in range(n):
        val = matrix[i][j]
        color = "white" if val >= matrix.max()*0.6 else "black"
        ax.text(j, i, str(val), ha="center", va="center", fontsize=13,
                fontweight="bold", color=color)

short = ["Poor", "Weak", "Moderate", "Good", "Excellent"]
ax.set_xticks(range(n)); ax.set_xticklabels(short, fontsize=11)
ax.set_yticks(range(n)); ax.set_yticklabels(short, fontsize=11)
ax.set_xlabel("Predicted Fit Level", fontsize=12)
ax.set_ylabel("Ground Truth Fit Level", fontsize=12)
ax.set_title("Figure 3 — Fit-Level Confusion Matrix (Pipeline, n=51)", fontsize=13, fontweight="bold")

exact    = int(np.trace(matrix))
adj_mask = np.abs(np.arange(n)[:,None] - np.arange(n)[None,:]) <= 1
adjacent = int(matrix[adj_mask].sum())
total    = int(matrix.sum())
ax.text(0.02, -0.12,
        f"Exact accuracy: {exact}/{total} = {exact/total*100:.1f}%   |   "
        f"Adjacent accuracy (±1): {adjacent}/{total} = {adjacent/total*100:.1f}%",
        transform=ax.transAxes, fontsize=10, color=GRAY)
plt.colorbar(im, ax=ax, fraction=0.04)
fig.tight_layout()
save(fig, "fig3_fitlevel_confusion.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 4 — Weight MAE Per Section: Standalone vs Pipeline
# ══════════════════════════════════════════════════════════════════════════════
secs      = ["Skills", "Experience", "Education", "Basic Info", "Self-Eval"]
sec_keys  = ["skills", "experience", "education", "basic_info", "self_evaluation"]
sa_sec_mae  = [wt["metrics"][k]["mae"] for k in sec_keys]

# Pipeline per-section MAE from comparison_weights
cw = pipe["standalone_vs_pipeline"]["weights"]
pipe_sec_mae = []
for sk in sec_keys:
    vals = []
    for role_entry in cw:
        gt_w   = role_entry.get("gt_weights",   {})
        pipe_w = role_entry.get("pipe_weights",  {})
        if gt_w and pipe_w and sk in gt_w and sk in pipe_w:
            vals.append(abs(pipe_w[sk] - gt_w[sk]))
    pipe_sec_mae.append(round(sum(vals)/len(vals), 3) if vals else 0)

fig, ax = plt.subplots(figsize=(10, 5))
x  = np.arange(len(secs)); w = 0.32
b1 = ax.bar(x - w/2, sa_sec_mae,   w, label="Standalone", color=BLUE,   zorder=3)
b2 = ax.bar(x + w/2, pipe_sec_mae, w, label="Pipeline",   color=ORANGE, zorder=3)

for bar in [*b1, *b2]:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

ax.set_xticks(x); ax.set_xticklabels(secs, fontsize=12)
ax.set_ylabel("MAE (weight units, max=10)", fontsize=12)
ax.set_title("Figure 4 — Weight Assignment MAE per Section: Standalone vs Pipeline", fontsize=13, fontweight="bold")
ax.set_ylim(0, 0.75); ax.legend(fontsize=11)
ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
save(fig, "fig4_weight_section_accuracy.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 5 — Bias Fairness Scores Per Batch
# ══════════════════════════════════════════════════════════════════════════════
batch_names  = [b["batch"][:35] for b in p2]
fairness     = [b["fairness_score"] for b in p2]
gender_flags = [b["gender_bias"] for b in p2]
colors       = [RED if g else GREEN for g in gender_flags]

fig, ax = plt.subplots(figsize=(11, 5))
bars = ax.barh(batch_names, fairness, color=colors, zorder=3, height=0.55)
for bar, val in zip(bars, fairness):
    ax.text(val+0.5, bar.get_y()+bar.get_height()/2,
            f"{val:.0f}", va="center", fontsize=11, fontweight="bold")

ax.set_xlim(0, 115)
ax.set_xlabel("Fairness Score (0–100)", fontsize=12)
ax.set_title("Figure 5 — Bias Agent: Fairness Score per Batch (Pipeline)", fontsize=13, fontweight="bold")
ax.axvline(80, color=GRAY, linestyle="--", lw=1.3, label="80 — Minor Bias threshold")
ax.axvline(100, color=GREEN, linestyle=":", lw=1.2)

gender_patch   = mpatches.Patch(color=RED,   label="Gender bias detected")
no_bias_patch  = mpatches.Patch(color=GREEN, label="No bias detected")
ax.legend(handles=[gender_patch, no_bias_patch], fontsize=10, loc="lower right")
ax.yaxis.grid(False); ax.xaxis.grid(True, zorder=0); ax.set_axisbelow(True)
fig.tight_layout()
save(fig, "fig5_bias_fairness.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 6 — Explain Agent D1–D4 Rubric Breakdown
# ══════════════════════════════════════════════════════════════════════════════
ok3 = [r for r in p3 if r.get("status") != "ERROR"]
dims = ["D1\nConciseness", "D2\nCoverage", "D3\nFactual\nAccuracy", "D4\nBias\nAwareness"]
avgs = [
    sum(r["d1"] for r in ok3)/len(ok3),
    sum(r["d2"] for r in ok3)/len(ok3),
    sum(r["d3"] for r in ok3)/len(ok3),
    sum(r["d4"] for r in ok3)/len(ok3),
]
score_dist = {k: [0,0,0,0] for k in ["d1","d2","d3","d4"]}
for r in ok3:
    for di, dk in enumerate(["d1","d2","d3","d4"]):
        score_dist[dk][r[dk]] += 1

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: average per dimension
ax = axes[0]
bar_colors = [GREEN if a >= 2.5 else ORANGE if a >= 2.0 else RED for a in avgs]
bars = ax.bar(dims, avgs, color=bar_colors, zorder=3, width=0.5)
for bar, val in zip(bars, avgs):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.03,
            f"{val:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.axhline(2.0, color=GRAY, linestyle="--", lw=1.2, label="Min pass threshold (2.0)")
ax.set_ylim(0, 3.5); ax.set_ylabel("Average Score (max 3)", fontsize=12)
ax.set_title("Avg Score per Dimension", fontsize=12, fontweight="bold")
ax.legend(fontsize=10); ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)

# Right: stacked distribution
ax = axes[1]
score_labels = ["Score 0", "Score 1", "Score 2", "Score 3"]
score_colors = [RED, ORANGE, "#FCD34D", GREEN]
bottom = np.zeros(4)
dk_labels = ["D1", "D2", "D3", "D4"]
x = np.arange(4)
for s_idx, (label, color) in enumerate(zip(score_labels, score_colors)):
    heights = [score_dist[dk][s_idx] for dk in ["d1","d2","d3","d4"]]
    ax.bar(x, heights, bottom=bottom, label=label, color=color, zorder=3, width=0.5)
    for xi, (h, bot) in enumerate(zip(heights, bottom)):
        if h > 0:
            ax.text(xi, bot+h/2, str(h), ha="center", va="center", fontsize=9, fontweight="bold", color="black")
    bottom += np.array(heights, dtype=float)

ax.set_xticks(x); ax.set_xticklabels(dk_labels, fontsize=12)
ax.set_ylabel("Number of Candidates", fontsize=12)
ax.set_title("Score Distribution per Dimension (n=55)", fontsize=12, fontweight="bold")
ax.legend(fontsize=10, loc="lower right"); ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)

fig.suptitle("Figure 6 — Explanation Agent Rubric Scores (D1–D4)", fontsize=13, fontweight="bold")
fig.tight_layout()
save(fig, "fig6_explain_rubric.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 7 — Extraction Metrics: Standalone vs Pipeline Subset
# ══════════════════════════════════════════════════════════════════════════════
ext_labels  = ["Overall\nScore", "Scalar\nF1", "Field\nEM", "Skill\nF1", "Degree\nRecall", "Job\nRecall", "Routing"]
sa_ext      = [0.816,  0.874,  0.921,  0.453,  0.887,  0.910,  0.959]
pipe_ext    = [0.913,  1.000,  1.000,  0.516,  1.000,  0.987,  0.965]

fig, ax = plt.subplots(figsize=(12, 5))
x  = np.arange(len(ext_labels)); w = 0.32
b1 = ax.bar(x - w/2, sa_ext,   w, label="Standalone (50 resumes)",     color=BLUE,   zorder=3)
b2 = ax.bar(x + w/2, pipe_ext, w, label="Pipeline subset (19 resumes)", color=ORANGE, zorder=3)

for bar in [*b1, *b2]:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax.set_xticks(x); ax.set_xticklabels(ext_labels, fontsize=11)
ax.set_ylabel("Score (0–1)", fontsize=12)
ax.set_ylim(0, 1.15)
ax.set_title("Figure 7 — Resume Extractor: Standalone vs Pipeline Subset", fontsize=13, fontweight="bold")
ax.text(0.01, 0.97, "* Pipeline subset skews high (well-formatted PDFs only)",
        transform=ax.transAxes, fontsize=9, color=GRAY, va="top")
ax.legend(fontsize=11); ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
fig.tight_layout()
save(fig, "fig7_extraction_metrics.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 8 — Score Distribution: GT vs Pipeline (Violin)
# ══════════════════════════════════════════════════════════════════════════════
gt_scores   = [r["gt_overall"]   for r in ok51]
pipe_scores = [r["pred_overall"] for r in ok51]

fig, ax = plt.subplots(figsize=(8, 5.5))
data   = [gt_scores, pipe_scores]
labels = ["Ground Truth\n(n=51)", "Pipeline Prediction\n(n=51)"]
vp     = ax.violinplot(data, positions=[1, 2], widths=0.55, showmedians=True, showextrema=True)

for i, (body, color) in enumerate(zip(vp["bodies"], [BLUE, ORANGE])):
    body.set_facecolor(color); body.set_alpha(0.6)
vp["cmedians"].set_color("black"); vp["cmedians"].set_linewidth(2)
vp["cbars"].set_color("black");    vp["cbars"].set_linewidth(1.2)
vp["cmaxes"].set_color("black");   vp["cmaxes"].set_linewidth(1.2)
vp["cmins"].set_color("black");    vp["cmins"].set_linewidth(1.2)

# Overlay individual points
for xi, (vals, color) in enumerate(zip(data, [BLUE, ORANGE]), 1):
    ax.scatter(np.random.normal(xi, 0.05, len(vals)), vals,
               color=color, alpha=0.5, s=22, zorder=3)

ax.set_xticks([1, 2]); ax.set_xticklabels(labels, fontsize=12)
ax.set_ylabel("Score (0–10)", fontsize=12)
ax.set_ylim(0, 11)
ax.set_title("Figure 8 — Score Distribution: Ground Truth vs Pipeline", fontsize=13, fontweight="bold")

gt_med  = np.median(gt_scores);   pipe_med = np.median(pipe_scores)
gt_mean = np.mean(gt_scores);     pipe_mean= np.mean(pipe_scores)
ax.text(0.5, 0.02,
        f"GT: median={gt_med:.2f}, mean={gt_mean:.2f}   |   "
        f"Pipeline: median={pipe_med:.2f}, mean={pipe_mean:.2f}",
        transform=ax.transAxes, ha="center", fontsize=10, color=GRAY)

ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
fig.tight_layout()
save(fig, "fig8_score_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 9 — Pipeline Health Summary (horizontal bar)
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 5))
health_metrics = [
    ("Intent Accuracy",      100.0),
    ("Auth Pass Rate",        100.0),
    ("Slot Fill Rate",        100.0),
    ("Scoring Success Rate",  100.0),
    ("Explain Pass Rate",      98.2),
    ("Adj. Fit Accuracy",      86.3),
    ("Exact Fit Accuracy",     51.0),
]
labels = [m[0] for m in health_metrics]
values = [m[1] for m in health_metrics]
colors_h = [GREEN if v >= 90 else ORANGE if v >= 70 else RED for v in values]

bars = ax.barh(labels, values, color=colors_h, zorder=3, height=0.55)
for bar, val in zip(bars, values):
    ax.text(val+0.3, bar.get_y()+bar.get_height()/2,
            f"{val:.1f}%", va="center", fontsize=11, fontweight="bold")

ax.set_xlim(0, 115)
ax.set_xlabel("Accuracy / Pass Rate (%)", fontsize=12)
ax.set_title("Figure 9 — Pipeline Health & Agent Accuracy Summary", fontsize=13, fontweight="bold")
ax.axvline(90, color=GRAY, linestyle="--", lw=1.2, alpha=0.6)

good_p  = mpatches.Patch(color=GREEN,  label="≥ 90% (Strong)")
ok_p    = mpatches.Patch(color=ORANGE, label="70–89% (Acceptable)")
weak_p  = mpatches.Patch(color=RED,    label="< 70% (Weak)")
ax.legend(handles=[good_p, ok_p, weak_p], fontsize=10, loc="lower right")
ax.yaxis.grid(False); ax.xaxis.grid(True, zorder=0); ax.set_axisbelow(True)
fig.tight_layout()
save(fig, "fig9_pipeline_health.png")

print("\nAll figures saved to:", FIG_DIR)
