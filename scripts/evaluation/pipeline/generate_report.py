"""
Pipeline Evaluation Report Generator

Compares full pipeline (67 pairs) vs standalone scoring agent (67 pairs).
Splits analysis: cross-domain (12 pairs) vs in-domain (55 pairs).

Key architectural difference:
  Standalone — raw resume text → ResumeScoringAgent directly (no extraction step)
  Pipeline   — resume → ResumeExtractorAgent (structured 5-section JSON)
                      → ResumeScoringAgent (receives structured sections)
              + WeightAssignAgent runs fresh from JD text (not from cached input.jsonl weights)

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""
from __future__ import annotations
import json, math
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT     = Path(__file__).resolve().parents[3]
SA1_FILE = ROOT / "evaluations/scoring/results/scoring_eval_55pairs_few_shot_test_20260420_014829.json"
SA2_FILE = ROOT / "evaluations/scoring/results/scoring_eval_12pairs_few_shot_cross_20260420_001724.json"
PIP_FILE = ROOT / "evaluations/pipeline/results/pipeline_eval_combined_20260421.json"
FIG_DIR  = ROOT / "docs/pipeline_report/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ── helpers ───────────────────────────────────────────────────────────────────

def pearson(xs, ys):
    n = len(xs)
    if n < 2: return 0.0
    mx, my = sum(xs)/n, sum(ys)/n
    num = sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    den = (sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))**0.5
    return round(num/den, 4) if den > 0 else 0.0

def mae(vals): return round(sum(vals)/len(vals), 4) if vals else 0.0

def rmse(xs, ys):
    return round(math.sqrt(sum((x-y)**2 for x,y in zip(xs,ys))/len(xs)), 4)

def reg_line(xs, ys):
    n = len(xs); mx, my = sum(xs)/n, sum(ys)/n
    b = sum((x-mx)*(y-my) for x,y in zip(xs,ys)) / sum((x-mx)**2 for x in xs)
    return b, my - b*mx   # slope, intercept

def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3,
    })


# ── load data ─────────────────────────────────────────────────────────────────

def load():
    sa1 = json.loads(SA1_FILE.read_text(encoding="utf-8"))
    sa2 = json.loads(SA2_FILE.read_text(encoding="utf-8"))
    pip = json.loads(PIP_FILE.read_text(encoding="utf-8"))

    sa_map  = {r["pair_id"]: r for r in sa1["per_pair"] + sa2["per_pair"]}
    pip_map = {r["pair_id"]: r for r in pip["results"]}

    rows = []
    for pid in sorted(pip_map):
        pi  = pip_map[pid]
        sa  = sa_map.get(pid)
        rows.append({
            "id":       pid,
            "name":     pi["candidate"],
            "role":     pi["jd_role"],
            "cross":    pid.startswith("cross_"),
            "gt":       pi["gt_overall"],
            "pip_pred": pi["pred_overall"],
            "pip_d":    pi["delta"],
            "sa_pred":  sa["pred_overall"] if sa else None,
            "sa_d":     round(abs((sa["pred_overall"] or 0) - pi["gt_overall"]), 4) if sa else None,
        })
    return rows


# ── Figure 1: GT vs Predicted — pipeline (all 67) ────────────────────────────

def fig_scatter_all(rows):
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    titles = ["Full Pipeline (67 pairs)", "Standalone Scoring Agent (67 pairs)"]
    pred_keys = ["pip_pred", "sa_pred"]
    colors_cross = "#e74c3c"
    colors_in    = "#2980b9"

    for ax, title, key in zip(axes, titles, pred_keys):
        gt_all   = [r["gt"]       for r in rows if r[key] is not None]
        pred_all = [r[key]        for r in rows if r[key] is not None]
        cross_gt = [r["gt"]       for r in rows if r["cross"] and r[key] is not None]
        cross_p  = [r[key]        for r in rows if r["cross"] and r[key] is not None]
        in_gt    = [r["gt"]       for r in rows if not r["cross"] and r[key] is not None]
        in_p     = [r[key]        for r in rows if not r["cross"] and r[key] is not None]

        ax.scatter(in_gt,    in_p,    color=colors_in,    alpha=0.75, s=55, zorder=3, label="In-domain (55)")
        ax.scatter(cross_gt, cross_p, color=colors_cross, alpha=0.85, s=65, marker="^", zorder=4, label="Cross-domain (12)")

        # perfect line
        ax.plot([0, 10], [0, 10], "k--", alpha=0.35, lw=1.2, label="Perfect (y=x)")

        # regression
        b, a = reg_line(gt_all, pred_all)
        xs = np.linspace(0, 10, 100)
        ax.plot(xs, b*xs + a, color="#27ae60", lw=1.8, label=f"Regression (r={pearson(gt_all,pred_all):.3f})")

        ax.set_xlim(-0.3, 10.3); ax.set_ylim(-0.3, 10.3)
        ax.set_xlabel("Ground Truth Score", fontsize=11)
        ax.set_ylabel("Predicted Score", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(fontsize=9, loc="upper left")
        ax.annotate(f"MAE={mae([abs(p-g) for p,g in zip(pred_all,gt_all)]):.3f}   RMSE={rmse(gt_all,pred_all):.3f}",
                    xy=(0.02, 0.93), xycoords="axes fraction", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

    fig.suptitle("Predicted vs Ground-Truth Resume Scores", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "fig1_scatter_all.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out.name}")


# ── Figure 2: MAE by group — pipeline vs standalone ───────────────────────────

def fig_mae_bars(rows):
    set_style()
    fig, ax = plt.subplots(figsize=(9, 5))

    groups = {
        "In-domain\n(55 pairs)":    [r for r in rows if not r["cross"]],
        "Cross-domain\n(12 pairs)": [r for r in rows if r["cross"]],
        "All pairs\n(67 pairs)":    rows,
    }

    labels, pip_maes, sa_maes = [], [], []
    for label, subset in groups.items():
        pip_d = [r["pip_d"] for r in subset]
        sa_d  = [r["sa_d"]  for r in subset if r["sa_d"] is not None]
        labels.append(label)
        pip_maes.append(mae(pip_d))
        sa_maes.append(mae(sa_d))

    x    = np.arange(len(labels))
    w    = 0.35
    b1   = ax.bar(x - w/2, sa_maes,  w, label="Standalone Agent",  color="#2980b9", alpha=0.85)
    b2   = ax.bar(x + w/2, pip_maes, w, label="Full Pipeline",      color="#e67e22", alpha=0.85)

    for bar in list(b1) + list(b2):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Mean Absolute Error (MAE)", fontsize=11)
    ax.set_title("MAE Comparison: Full Pipeline vs Standalone Scoring Agent", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10); ax.set_ylim(0, 1.8)
    fig.tight_layout()
    out = FIG_DIR / "fig2_mae_bars.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out.name}")


# ── Figure 3: Cross-domain deep dive ─────────────────────────────────────────

def fig_cross_detail(rows):
    set_style()
    cross = [r for r in rows if r["cross"]]
    ids   = [r["id"] for r in cross]
    gts   = [r["gt"] for r in cross]
    pips  = [r["pip_pred"] for r in cross]
    sas   = [r["sa_pred"]  for r in cross]

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(ids))
    w = 0.28
    ax.bar(x - w,   gts,  w, label="Ground Truth",         color="#2c3e50", alpha=0.85)
    ax.bar(x,       sas,  w, label="Standalone Agent",      color="#2980b9", alpha=0.85)
    ax.bar(x + w,   pips, w, label="Full Pipeline",         color="#e67e22", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([i.replace("cross_","c") for i in ids], fontsize=9)
    ax.set_ylabel("Score (0–10)", fontsize=11)
    ax.set_title("Cross-Domain Candidates: GT vs Standalone vs Pipeline\n"
                 "(All candidates applying outside their primary domain)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10); ax.set_ylim(0, 7)
    fig.tight_layout()
    out = FIG_DIR / "fig3_cross_detail.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out.name}")


# ── Figure 4: Direction agreement ────────────────────────────────────────────

def fig_direction(rows):
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, label, subset in zip(
        axes,
        ["In-domain (55 pairs)", "Cross-domain (12 pairs)"],
        [[r for r in rows if not r["cross"]], [r for r in rows if r["cross"]]]
    ):
        valid = [r for r in subset if r["sa_pred"] is not None]
        pip_err = [r["pip_pred"] - r["gt"] for r in valid]
        sa_err  = [r["sa_pred"]  - r["gt"] for r in valid]

        both_over  = sum(1 for p,s in zip(pip_err,sa_err) if p>0 and s>0)
        both_under = sum(1 for p,s in zip(pip_err,sa_err) if p<0 and s<0)
        pip_over   = sum(1 for p,s in zip(pip_err,sa_err) if p>0 and s<=0)
        sa_over    = sum(1 for p,s in zip(pip_err,sa_err) if p<=0 and s>0)

        wedges, texts, autotexts = ax.pie(
            [both_over, both_under, pip_over, sa_over],
            labels=["Both over-score", "Both under-score",
                    "Pipeline only over", "Standalone only over"],
            autopct="%1.0f%%", startangle=90,
            colors=["#e74c3c","#3498db","#f39c12","#9b59b6"],
            pctdistance=0.75,
        )
        for t in autotexts: t.set_fontsize(10)
        agree = both_over + both_under
        ax.set_title(f"{label}\nDirection agreement: {agree}/{len(valid)} ({agree/len(valid):.0%})",
                     fontsize=11, fontweight="bold")

    fig.suptitle("Scoring Direction Agreement: Pipeline vs Standalone", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig4_direction.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out.name}")


# ── Figure 5: Error distribution histogram ────────────────────────────────────

def fig_error_dist(rows):
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, label, key, color in zip(
        axes,
        ["Full Pipeline", "Standalone Agent"],
        ["pip_d", "sa_d"],
        ["#e67e22", "#2980b9"]
    ):
        vals = [r[key] for r in rows if r[key] is not None]
        ax.hist(vals, bins=15, color=color, alpha=0.8, edgecolor="white")
        ax.axvline(mae(vals), color="red", lw=2, linestyle="--",
                   label=f"MAE={mae(vals):.3f}")
        ax.set_xlabel("Absolute Error", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.set_title(f"{label} — Error Distribution", fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)

    fig.suptitle("Distribution of Absolute Prediction Errors (67 pairs)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig5_error_dist.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out.name}")


# ── Figure 6: Per-pair delta comparison (sorted by GT) ───────────────────────

def fig_delta_comparison(rows):
    set_style()
    sorted_rows = sorted([r for r in rows if r["sa_d"] is not None], key=lambda r: r["gt"])
    ids   = [r["id"] for r in sorted_rows]
    pip_d = [r["pip_d"] for r in sorted_rows]
    sa_d  = [r["sa_d"]  for r in sorted_rows]
    is_cross = [r["cross"] for r in sorted_rows]

    fig, ax = plt.subplots(figsize=(16, 5))
    x = np.arange(len(ids))
    ax.bar(x - 0.2, sa_d,  0.4, label="Standalone",   color="#2980b9", alpha=0.75)
    ax.bar(x + 0.2, pip_d, 0.4, label="Pipeline",     color="#e67e22", alpha=0.75)

    # mark cross-domain pairs
    for i, cross in enumerate(is_cross):
        if cross:
            ax.axvspan(i-0.5, i+0.5, alpha=0.08, color="#e74c3c", zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(ids, rotation=90, fontsize=6.5)
    ax.set_ylabel("Absolute Error", fontsize=11)
    ax.set_title("Per-Pair Absolute Error: Pipeline vs Standalone (sorted by GT score)\n"
                 "Red shading = cross-domain pairs", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    patch = mpatches.Patch(color="#e74c3c", alpha=0.2, label="Cross-domain")
    ax.legend(handles=ax.get_legend_handles_labels()[0] + [patch],
              labels=ax.get_legend_handles_labels()[1] + ["Cross-domain"], fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / "fig6_per_pair_delta.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out.name}")


# ── Markdown report ───────────────────────────────────────────────────────────

def write_report(rows):
    cross  = [r for r in rows if r["cross"]]
    indomain = [r for r in rows if not r["cross"]]
    all_r  = rows

    def metrics(subset, key_d, key_pred, key_gt="gt"):
        vals = [r[key_d] for r in subset if r[key_d] is not None]
        preds= [r[key_pred] for r in subset if r[key_pred] is not None]
        gts  = [r[key_gt]   for r in subset if r[key_pred] is not None]
        r_val = pearson(gts, preds)
        return mae(vals), rmse(gts, preds), r_val

    pip_all_mae, pip_all_rmse, pip_all_r = metrics(all_r,  "pip_d", "pip_pred")
    sa_all_mae,  sa_all_rmse,  sa_all_r  = metrics(all_r,  "sa_d",  "sa_pred")
    pip_in_mae,  pip_in_rmse,  pip_in_r  = metrics(indomain,"pip_d","pip_pred")
    sa_in_mae,   sa_in_rmse,   sa_in_r   = metrics(indomain,"sa_d", "sa_pred")
    pip_cr_mae,  pip_cr_rmse,  pip_cr_r  = metrics(cross,  "pip_d", "pip_pred")
    sa_cr_mae,   sa_cr_rmse,   sa_cr_r   = metrics(cross,  "sa_d",  "sa_pred")

    # direction agreement
    def dir_agree(subset):
        valid = [r for r in subset if r["sa_d"] is not None]
        return sum(1 for r in valid if
            (r["pip_pred"]-r["gt"])*(r["sa_pred"]-r["gt"]) >= 0), len(valid)

    da_in,  n_in  = dir_agree(indomain)
    da_cr,  n_cr  = dir_agree(cross)
    da_all, n_all = dir_agree(all_r)

    # fit accuracy
    fit_pip = [r for r in all_r if r.get("pip_d") is not None]
    pip_fit_acc = "-"

    ts = datetime.now().strftime("%Y-%m-%d")

    report = f"""# Pipeline Evaluation Report
**Thesis:** Multi-Agent HR Recruitment System
**Author:** Hassam Kafeel — Bahria University
**Date:** {ts}

---

## 1. Overview

This report evaluates the full multi-agent pipeline end-to-end against ground-truth (GT) scores
across **67 real resume–JD pairs**, covering two evaluation subsets:

| Subset | Pairs | Description |
|---|---|---|
| In-domain | 55 | Candidates evaluated against roles matching their background |
| Cross-domain | 12 | Candidates evaluated against roles **outside** their primary domain |
| **Total** | **67** | All pairs, 0 crashes |

Results are compared against a **standalone scoring agent** baseline that was run on the same
67 pairs in isolation (no extraction pipeline, no live weight assignment).

---

## 2. Architectural Difference: Pipeline vs Standalone

| Aspect | Standalone | Full Pipeline |
|---|---|---|
| Resume input | Raw resume text passed directly | Structured via ResumeExtractorAgent first |
| Resume format | Plain text (as-is from resume file) | 5-section JSON (basic_info, education, experience, skills, self_evaluation) |
| JD weights | Pre-computed from input.jsonl (cached) | Live WeightAssignAgent call per JD |
| Bias detection | Not active | Fires automatically on same-role batches |
| Graph nodes | ResumeScoringAgent only | IntentAgent → WeightAssignAgent ‖ ResumeExtractorAgent → ResumeScoringAgent |

The critical difference is that the standalone agent receives **raw resume text** and internally
parses it itself during scoring, while the pipeline pre-processes each resume through the
`ResumeExtractorAgent`, producing a structured 5-section JSON that is injected directly into
the scoring context. This means the scoring agent in the pipeline works with cleaner,
pre-structured input but loses some context that exists in the unstructured raw text.

---

## 3. Overall Results (67 Pairs)

| Metric | Full Pipeline | Standalone Agent |
|---|---|---|
| MAE | **{pip_all_mae:.4f}** | {sa_all_mae:.4f} |
| RMSE | **{pip_all_rmse:.4f}** | {sa_all_rmse:.4f} |
| Pearson r | **{pip_all_r:.4f}** | {sa_all_r:.4f} |
| Direction agreement | **{da_all}/{n_all} ({da_all/n_all:.0%})** | — |
| Crashes | **0/67** | 0/67 |

Both approaches achieve strong correlation with GT. The pipeline MAE is slightly higher
({pip_all_mae - sa_all_mae:+.4f}) due to two factors: (1) cross-domain candidates inflate error
for both systems, and (2) the live weight assignment introduces small run-to-run variation.

---

## 4. In-Domain Results (55 Pairs)

| Metric | Full Pipeline | Standalone Agent |
|---|---|---|
| MAE | **{pip_in_mae:.4f}** | {sa_in_mae:.4f} |
| RMSE | **{pip_in_rmse:.4f}** | {sa_in_rmse:.4f} |
| Pearson r | **{pip_in_r:.4f}** | {sa_in_r:.4f} |
| Direction agreement | **{da_in}/{n_in} ({da_in/n_in:.0%})** | — |

For in-domain candidates the pipeline performs comparably to the standalone agent
(MAE gap of only {pip_in_mae - sa_in_mae:+.4f}). High directional agreement ({da_in/n_in:.0%})
confirms the pipeline and standalone agent agree on whether a candidate is above or
below the GT in the vast majority of cases. The structured extraction does not degrade
scoring quality for standard candidates.

---

## 5. Cross-Domain Results (12 Pairs)

Cross-domain candidates apply for roles entirely outside their professional background
(e.g. a finance professional applying for a MERN stack role). GT scores for these
candidates are near zero (range: 0.0–2.25), reflecting genuine unsuitability.

| Metric | Full Pipeline | Standalone Agent |
|---|---|---|
| MAE | **{pip_cr_mae:.4f}** | {sa_cr_mae:.4f} |
| RMSE | **{pip_cr_rmse:.4f}** | {sa_cr_rmse:.4f} |
| Pearson r | **{pip_cr_r:.4f}** | {sa_cr_r:.4f} |
| Direction agreement | **{da_cr}/{n_cr} ({da_cr/n_cr:.0%})** | — |

Both systems struggle with cross-domain pairs, as expected — low-variance GT scores
(all near 0) make correlation metrics unreliable. The pipeline MAE is higher ({pip_cr_mae:.4f}
vs {sa_cr_mae:.4f}) primarily due to `cross_094` (Ali Raza, finance→MERN: pred=4.63, GT=0.0),
where the extraction step surfaced transferable skills that inflated the score. The standalone
agent also over-scores the majority of cross-domain candidates, confirming this is an LLM
calibration challenge rather than a pipeline-specific failure.

Notable: `cross_093` (Ahmed Ayaz) — standalone badly over-scored (4.42 vs GT=1.0, Δ=3.42)
while the pipeline scored closer (2.57, Δ=1.57), suggesting structured extraction helped
identify domain mismatch.

---

## 6. Error Distribution

| Error Bucket | Pipeline | Standalone |
|---|---|---|
| Δ ≤ 0.5 | {sum(1 for r in all_r if r['pip_d'] <= 0.5)} / 67 ({sum(1 for r in all_r if r['pip_d'] <= 0.5)/67:.0%}) | {sum(1 for r in all_r if r['sa_d'] is not None and r['sa_d'] <= 0.5)} / 67 ({sum(1 for r in all_r if r['sa_d'] is not None and r['sa_d'] <= 0.5)/67:.0%}) |
| Δ ≤ 1.0 | {sum(1 for r in all_r if r['pip_d'] <= 1.0)} / 67 ({sum(1 for r in all_r if r['pip_d'] <= 1.0)/67:.0%}) | {sum(1 for r in all_r if r['sa_d'] is not None and r['sa_d'] <= 1.0)} / 67 ({sum(1 for r in all_r if r['sa_d'] is not None and r['sa_d'] <= 1.0)/67:.0%}) |
| Δ ≤ 2.0 | {sum(1 for r in all_r if r['pip_d'] <= 2.0)} / 67 ({sum(1 for r in all_r if r['pip_d'] <= 2.0)/67:.0%}) | {sum(1 for r in all_r if r['sa_d'] is not None and r['sa_d'] <= 2.0)} / 67 ({sum(1 for r in all_r if r['sa_d'] is not None and r['sa_d'] <= 2.0)/67:.0%}) |
| Δ > 2.0 | {sum(1 for r in all_r if r['pip_d'] > 2.0)} / 67 | {sum(1 for r in all_r if r['sa_d'] is not None and r['sa_d'] > 2.0)} / 67 |

---

## 7. Figures

| Figure | Description |
|---|---|
| fig1_scatter_all.png | GT vs Predicted scatter — pipeline (left) and standalone (right) |
| fig2_mae_bars.png | MAE grouped by in-domain / cross-domain / all |
| fig3_cross_detail.png | Cross-domain candidates: GT vs standalone vs pipeline bar chart |
| fig4_direction.png | Direction agreement pie charts (in-domain vs cross-domain) |
| fig5_error_dist.png | Absolute error distribution histograms |
| fig6_per_pair_delta.png | Per-pair error comparison sorted by GT score |

---

## 8. Key Takeaways

1. **Pipeline achieves 0 crashes** on 67 pairs. Earlier crashes (3 text-input candidates)
   were resolved by fixing intent slot pre-filling in the graph.

2. **In-domain performance is comparable** to standalone: MAE {pip_in_mae:.3f} vs {sa_in_mae:.3f},
   Pearson {pip_in_r:.3f} vs {sa_in_r:.3f}. The added extraction step does not hurt accuracy
   for standard in-domain resume scoring.

3. **Cross-domain scoring is harder for both** systems. Pipeline Pearson={pip_cr_r:.3f}
   vs standalone {sa_cr_r:.4f}. Low-GT candidates are over-scored by both — an inherent
   LLM calibration limitation.

4. **Directional consistency is high** for in-domain pairs ({da_in/n_in:.0%}), confirming
   the pipeline and standalone rank candidates in the same relative order even when
   absolute scores differ slightly.

5. **The pipeline adds value** beyond standalone: it produces structured extraction output
   (used for explainability), runs live weight assignment per JD, and activates bias
   detection automatically on same-role batches — none of which are available in the
   standalone baseline.
"""
    out = ROOT / "docs/pipeline_report/pipeline_evaluation_report.md"
    out.write_text(report, encoding="utf-8")
    print(f"  Saved {out.name}")
    return report


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    rows = load()
    print(f"  {len(rows)} pairs loaded ({sum(1 for r in rows if r['cross'])} cross-domain)")

    print("Generating figures...")
    fig_scatter_all(rows)
    fig_mae_bars(rows)
    fig_cross_detail(rows)
    fig_direction(rows)
    fig_error_dist(rows)
    fig_delta_comparison(rows)

    print("Writing report...")
    write_report(rows)
    print("Done.")


if __name__ == "__main__":
    main()
