"""
Figures for the 107-pair reference scoring report (few vs zero-shot; HR, IT, Finance).

Output: evaluations/scoring/thesis_figures_107/

Run after:
  python scripts/tools/build_scoring_107_reference_bundle.py
  python scripts/evaluation/scoring/visualize_107_reference_report.py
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
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "evaluations" / "scoring" / "thesis_figures_107"
BUNDLE_DEFAULT = (
    ROOT / "evaluations" / "scoring" / "results" / "final_bundle" / "scoring_107_reference_bundle.json"
)

BU_NAVY = "#1B2A6B"
BU_GOLD = "#C9A84C"
BU_LIGHT = "#E8EBF5"
PASS_CLR = "#16A34A"
FAIL_CLR = "#DC2626"
NEUTRAL = "#94A3B8"

FIT_LEVELS = ["Poor Fit", "Weak Fit", "Moderate Fit", "Good Fit", "Excellent Fit"]
SECTIONS = ["basic_info", "skills", "experience", "education", "self_evaluation"]
DOMAIN_ORDER = ["hr", "it", "finance"]


def _save(fig: plt.Figure, name: str) -> None:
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


def _load_bundle(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fig107_overview_dual(few: dict, zero: dict) -> None:
    o_f = few["metrics"]["overall"]
    o_z = zero["metrics"]["overall"]
    all_labels = ["MAE", "RMSE", "Pearson r", "Exact fit", "Within-1 fit", "Tier match"]
    # Scale percentages to 0–1 like original fig1
    vf_all = [
        o_f.get("mae", 0),
        o_f.get("rmse", 0),
        o_f.get("pearson_r", 0),
        o_f.get("exact_fit_pct", 0) / 100.0,
        o_f.get("within1_fit_pct", 0) / 100.0,
        o_f.get("tier_match_pct", 0) / 100.0,
    ]
    vz_all = [
        o_z.get("mae", 0),
        o_z.get("rmse", 0),
        o_z.get("pearson_r", 0),
        o_z.get("exact_fit_pct", 0) / 100.0,
        o_z.get("within1_fit_pct", 0) / 100.0,
        o_z.get("tier_match_pct", 0) / 100.0,
    ]
    # If both tier-match bars are zero, remove this empty metric from display.
    keep_idx = [
        i for i, lab in enumerate(all_labels)
        if not (lab == "Tier match" and vf_all[i] == 0 and vz_all[i] == 0)
    ]
    labels = [all_labels[i] for i in keep_idx]
    vf = [vf_all[i] for i in keep_idx]
    vz = [vz_all[i] for i in keep_idx]
    x = np.arange(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - w / 2, vf, w, label="Few-shot (107)", color=BU_NAVY, alpha=0.88, edgecolor="white")
    ax.bar(x + w / 2, vz, w, label="Zero-shot (107)", color=BU_GOLD, alpha=0.88, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, rotation=15, ha="right")
    ax.set_ylabel("Score or fraction", fontsize=11)
    ax.axhline(1.0, color=NEUTRAL, linewidth=0.8, linestyle="--", label="Unity (for r / % metrics)")
    ax.set_facecolor(BU_LIGHT)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
        frameon=True,
        fontsize=10,
    )
    fig.subplots_adjust(top=0.86, right=0.78)
    fig.suptitle(
        "Aggregate metrics: few-shot vs zero-shot (N=107; domains HR, IT, Finance)",
        fontsize=12,
        fontweight="bold",
        color=BU_NAVY,
        y=0.98,
    )
    _save(fig, "fig107_1_overview_few_vs_zero")


def fig107_section_dual(few: dict, zero: dict) -> None:
    ps_f = few["metrics"]["per_section"]
    ps_z = zero["metrics"]["per_section"]
    sections = [s for s in SECTIONS if s in ps_f and s in ps_z]
    x = np.arange(len(sections))
    w = 0.35
    mae_f = [ps_f[s]["mae"] for s in sections]
    mae_z = [ps_z[s]["mae"] for s in sections]
    labels = [s.replace("_", " ").title() for s in sections]

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    ax.bar(x - w / 2, mae_f, w, label="Few-shot MAE", color=BU_NAVY, alpha=0.88)
    ax.bar(x + w / 2, mae_z, w, label="Zero-shot MAE", color=BU_GOLD, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("MAE (section score)", fontsize=11)
    ax.set_title("Per-section MAE — few-shot vs zero-shot", fontsize=12, fontweight="bold", color=BU_NAVY)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.legend(loc="upper right", frameon=True, fontsize=10)
    ax.set_facecolor(BU_LIGHT)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, "fig107_2_section_mae_dual")


def _confusion_matrix(pairs: list[dict]) -> np.ndarray:
    n = len(FIT_LEVELS)
    matrix = np.zeros((n, n), dtype=int)
    for p in pairs:
        if not p.get("pred_fit_level") or not p.get("gt_fit"):
            continue
        try:
            pi = FIT_LEVELS.index(p["pred_fit_level"])
            gi = FIT_LEVELS.index(p["gt_fit"])
        except ValueError:
            continue
        matrix[gi][pi] += 1
    return matrix


def fig107_fit_dual(few: dict, zero: dict) -> None:
    pf = [p for p in few.get("per_pair", []) if p.get("pred_fit_level") and p.get("gt_fit")]
    pz = [p for p in zero.get("per_pair", []) if p.get("pred_fit_level") and p.get("gt_fit")]
    mf, mz = _confusion_matrix(pf), _confusion_matrix(pz)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.5, 5.8))
    short = [l.replace(" Fit", "") for l in FIT_LEVELS]
    for ax, m, title in (ax0, mf, "Few-shot"), (ax1, mz, "Zero-shot"):
        im = ax.imshow(m, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(FIT_LEVELS)))
        ax.set_yticks(range(len(FIT_LEVELS)))
        ax.set_xticklabels(short, fontsize=9, rotation=25, ha="right")
        ax.set_yticklabels(short, fontsize=9)
        ax.set_xlabel("Predicted fit", fontsize=10)
        ax.set_ylabel("Ground-truth fit", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold", color=BU_NAVY)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                val = int(m[i, j])
                color = "white" if m.max() > 0 and val > m.max() / 2 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=10)
        plt.colorbar(im, ax=ax, shrink=0.75, fraction=0.046, pad=0.04)
    fig.suptitle("Fit-level confusion (107 pairs)", fontsize=12, fontweight="bold", color=BU_NAVY, y=1.02)
    fig.tight_layout()
    _save(fig, "fig107_3_fit_confusion_dual")


def fig107_domain_macro_dual(few: dict, zero: dict) -> None:
    pd_f = few["metrics"].get("per_domain", {})
    pd_z = zero["metrics"].get("per_domain", {})
    domains = [d for d in DOMAIN_ORDER if d in pd_f or d in pd_z]
    if not domains:
        print("  fig107_4 skipped — no per_domain")
        return

    def collect(pd: dict) -> tuple[list[float], list[float], list[int]]:
        maes, rs, ns = [], [], []
        for d in domains:
            block = pd.get(d, {})
            maes.append(float(block.get("mae", 0)))
            rs.append(float(block.get("pearson_r", 0)))
            ns.append(int(block.get("n", 0)))
        return maes, rs, ns

    m_f, r_f, n_f = collect(pd_f)
    m_z, r_z, n_z = collect(pd_z)
    x = np.arange(len(domains))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.5))
    ax1.bar(x - w / 2, m_f, w, label="Few-shot", color=BU_NAVY, alpha=0.88)
    ax1.bar(x + w / 2, m_z, w, label="Zero-shot", color=BU_GOLD, alpha=0.88)
    for i, d in enumerate(domains):
        ax1.text(
            i,
            max(m_f[i], m_z[i]) + 0.06,
            f"n={n_f[i]}",
            ha="center",
            fontsize=8,
            color="dimgray",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([d.upper() for d in domains], fontsize=11)
    ax1.set_ylabel("MAE (overall)", fontsize=11)
    ax1.set_title("MAE by macro domain", fontsize=11, fontweight="bold", color=BU_NAVY)
    ax1.legend(loc="upper right", fontsize=10)
    ax1.set_facecolor(BU_LIGHT)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x - w / 2, r_f, w, label="Few-shot", color=BU_NAVY, alpha=0.88)
    ax2.bar(x + w / 2, r_z, w, label="Zero-shot", color=BU_GOLD, alpha=0.88)
    ax2.set_xticks(x)
    ax2.set_xticklabels([d.upper() for d in domains], fontsize=11)
    ax2.set_ylabel("Pearson r", fontsize=11)
    ax2.set_ylim(0, 1.08)
    ax2.set_title("Pearson r by macro domain", fontsize=11, fontweight="bold", color=BU_NAVY)
    ax2.legend(loc="lower right", fontsize=10)
    ax2.set_facecolor(BU_LIGHT)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Domain-wise performance (HR, IT, Finance)",
        fontsize=12,
        fontweight="bold",
        color=BU_NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, "fig107_4_domain_macro_dual")


def _scatter_panel(ax, data: dict, title: str) -> None:
    pairs = [
        p
        for p in data.get("per_pair", [])
        if p.get("pred_overall") is not None and p.get("gt_overall") is not None
    ]
    if not pairs:
        ax.set_visible(False)
        return
    gt_vals = [p["gt_overall"] for p in pairs]
    pred_vals = [p["pred_overall"] for p in pairs]
    domains = [p.get("_domain", "unknown") for p in pairs]
    domain_colors = {"finance": BU_NAVY, "hr": BU_GOLD, "it": PASS_CLR, "unknown": NEUTRAL}
    colors_pts = [domain_colors.get(d, NEUTRAL) for d in domains]
    ax.scatter(gt_vals, pred_vals, c=colors_pts, s=42, alpha=0.82, edgecolors="white", linewidth=0.45)
    ax.plot([0, 10], [0, 10], "--", color="black", linewidth=1.0, alpha=0.45, label="Perfect")
    if len(gt_vals) >= 2:
        m, b = np.polyfit(gt_vals, pred_vals, 1)
        xf = np.linspace(min(gt_vals), max(gt_vals), 80)
        ax.plot(xf, m * xf + b, "-", color=FAIL_CLR, linewidth=1.4, label=f"OLS slope={m:.2f}")
    r = data["metrics"]["overall"].get("pearson_r", 0)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 10.5)
    ax.set_xlabel("GT overall (0–10)", fontsize=10)
    ax.set_ylabel("Predicted overall (0–10)", fontsize=10)
    ax.set_title(f"{title} (Pearson r={r:.3f})", fontsize=10, fontweight="bold", color=BU_NAVY)
    ax.set_facecolor(BU_LIGHT)
    ax.grid(alpha=0.28)
    patch_handles = [
        mpatches.Patch(color=domain_colors[d], label=d.upper())
        for d in ("hr", "it", "finance")
        if d in set(domains)
    ]
    line_handles = [
        Line2D([0], [0], color="black", linestyle="--", linewidth=1.0, label="Perfect"),
        Line2D([0], [0], color=FAIL_CLR, linestyle="-", linewidth=1.4, label="OLS fit"),
    ]
    ax.legend(handles=patch_handles + line_handles, loc="upper left", fontsize=8, framealpha=0.95)


def fig107_scatter_dual(few: dict, zero: dict) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5.8))
    _scatter_panel(ax0, few, "Few-shot")
    _scatter_panel(ax1, zero, "Zero-shot")
    fig.suptitle("Predicted vs ground-truth overall score", fontsize=12, fontweight="bold", color=BU_NAVY, y=1.02)
    fig.tight_layout()
    _save(fig, "fig107_5_scatter_dual")


def fig107_confidence_pie_hist(data: dict, label: str) -> None:
    pairs = [p for p in data.get("per_pair", []) if p.get("pred_confidence") is not None]
    if not pairs:
        print("  fig107_6 skipped")
        return
    confs = [p["pred_confidence"] for p in pairs]
    conf_levels = [p.get("pred_confidence_level", "unknown") for p in pairs]
    level_order = ["very_high", "high", "medium", "low", "very_low"]
    level_colors = [PASS_CLR, "#22C55E", BU_GOLD, "#F97316", FAIL_CLR]
    level_counts = [conf_levels.count(l) for l in level_order]
    non_zero = [(l, c, col) for l, c, col in zip(level_order, level_counts, level_colors) if c > 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.5))
    wedges, texts, autotexts = ax1.pie(
        [x[1] for x in non_zero],
        labels=None,
        colors=[x[2] for x in non_zero],
        autopct="%1.1f%%",
        pctdistance=0.72,
        startangle=90,
        textprops={"fontsize": 10},
        wedgeprops={"linewidth": 1, "edgecolor": "white"},
    )
    for t in autotexts:
        t.set_fontsize(9)
    leg_lbl = [f"{x[0].replace('_', ' ').title()} (n={x[1]})" for x in non_zero]
    ax1.legend(
        wedges,
        leg_lbl,
        title="Confidence band",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=9,
        borderaxespad=0,
    )
    ax1.set_title(f"Confidence levels — {label}", fontsize=11, fontweight="bold", color=BU_NAVY)

    ax2.hist(confs, bins=18, color=BU_NAVY, alpha=0.85, edgecolor="white")
    ax2.axvline(float(np.mean(confs)), color=BU_GOLD, linewidth=2.0, linestyle="--", label=f"Mean={np.mean(confs):.3f}")
    ax2.set_xlabel("Confidence score", fontsize=10)
    ax2.set_ylabel("Count", fontsize=10)
    ax2.set_title("Confidence histogram", fontsize=11, fontweight="bold", color=BU_NAVY)
    ax2.legend(loc="upper right", fontsize=10)
    ax2.set_facecolor(BU_LIGHT)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, "fig107_6_confidence_few")


def fig107_pair_type_dual(few: dict, zero: dict) -> None:
    ppt_f = few["metrics"].get("per_pair_type", {})
    ppt_z = zero["metrics"].get("per_pair_type", {})
    types = sorted(set(ppt_f) | set(ppt_z))
    if len(types) < 2:
        print("  fig107_7 skipped")
        return
    x = np.arange(len(types))
    w = 0.36
    m_f = [ppt_f.get(t, {}).get("mae", 0) for t in types]
    m_z = [ppt_z.get(t, {}).get("mae", 0) for t in types]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w / 2, m_f, w, label="Few-shot MAE", color=BU_NAVY, alpha=0.88)
    ax.bar(x + w / 2, m_z, w, label="Zero-shot MAE", color=BU_GOLD, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_", " ").title() for t in types], fontsize=10)
    ax.set_ylabel("MAE", fontsize=11)
    ax.set_title("Pair-type breakdown (matched vs cross-domain, etc.)", fontsize=11, fontweight="bold", color=BU_NAVY)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_facecolor(BU_LIGHT)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, "fig107_7_pair_type_dual")


def fig107_consistency(cons: dict) -> None:
    if not cons:
        print("  fig107_8 skipped — no consistency block")
        return
    items = sorted(cons.items(), key=lambda kv: kv[1].get("std", 0), reverse=True)
    ids = [k for k, _ in items]
    stds = [float(v.get("std", 0)) for _, v in items]

    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.35 * len(ids))))
    y = np.arange(len(ids))
    ax.barh(y, stds, color=BU_NAVY, alpha=0.88, height=0.55, label="Std dev (3 runs, overall score)")
    ax.set_yticks(y)
    ax.set_yticklabels(ids, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Standard deviation on 0–10 overall scale", fontsize=10)
    ax.set_title(
        "Repeatability — 10 pairs × 3 few-shot runs (std dev only)",
        fontsize=11,
        fontweight="bold",
        color=BU_NAVY,
    )
    ax.legend(loc="lower right", fontsize=10)
    ax.set_facecolor(BU_LIGHT)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save(fig, "fig107_8_consistency")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=str, default=str(BUNDLE_DEFAULT))
    args = p.parse_args()
    bundle_path = Path(args.bundle)
    if not bundle_path.exists():
        print("Missing bundle; run: python scripts/tools/build_scoring_107_reference_bundle.py", file=sys.stderr)
        sys.exit(1)
    bundle = _load_bundle(bundle_path)
    few, zero = bundle["few"], bundle["zero"]
    cons = bundle.get("consistency") or few.get("consistency") or {}

    print(f"Writing figures to {FIG_DIR}\n")
    fig107_overview_dual(few, zero)
    fig107_section_dual(few, zero)
    fig107_fit_dual(few, zero)
    fig107_domain_macro_dual(few, zero)
    fig107_scatter_dual(few, zero)
    fig107_confidence_pie_hist(few, "few-shot 107")
    fig107_pair_type_dual(few, zero)
    fig107_consistency(cons)
    print("\nDone.")


if __name__ == "__main__":
    main()
