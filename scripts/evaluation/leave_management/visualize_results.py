"""
Leave Management Agent — Evaluation Visualiser

Generates figures from the leave evaluation JSON for the thesis report.

Figures produced (PNG + PDF, 300 dpi):
  fig1_leave_results   — scenario pass/fail with expected vs actual outcome
  fig2_policy_coverage — heatmap: which scenarios tested which policy rules
  fig3_leave_summary   — summary bar + entitlements table

Output dir: evaluations/leave_management/thesis_figures/

Usage:
    python scripts/visualize_leave_results.py
    python scripts/visualize_leave_results.py --file path/to/leave_eval.json

Author: Hassam Kafeel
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
EVAL_DIR = BASE_DIR / "evaluations" / "leave_management"
FIG_DIR  = EVAL_DIR / "thesis_figures"

# Bahria University palette
BU_NAVY  = "#1B2A6B"
BU_GOLD  = "#C9A84C"
PASS_CLR = "#16A34A"   # green
FAIL_CLR = "#DC2626"   # red
NEUTRAL  = "#94A3B8"   # slate


def _normalise(data: dict) -> dict:
    """
    Normalise both old (13-scenario) and new (22-scenario) JSON schemas
    so visualisation functions see a consistent `data["metadata"]` dict.
    """
    if "metadata" in data and "passed" in data["metadata"]:
        return data  # old schema — already has metadata.passed/failed/pass_rate

    # New schema: metrics.overall holds the summary
    m = data.get("metrics", {}).get("overall", {})
    passed   = m.get("passed", 0)
    total    = m.get("total",  len(data.get("results", [])))
    failed   = total - passed
    pass_pct = m.get("pass_pct", 0)

    data["metadata"] = {
        "timestamp":       data.get("metadata", {}).get("timestamp", ""),
        "evaluation_date": data.get("metadata", {}).get("date_of_eval", ""),
        "total_scenarios": total,
        "passed":          passed,
        "failed":          failed,
        "pass_rate":       round(pass_pct / 100, 4),
    }
    return data


def load_latest(path: Path | None = None) -> dict:
    if path:
        with open(path, encoding="utf-8") as f:
            return _normalise(json.load(f))
    files = sorted(EVAL_DIR.glob("leave_eval_*.json"), reverse=True)
    if not files:
        print("ERROR: No leave_eval_*.json found. Run evaluate_leave_agent.py first.")
        sys.exit(1)
    print(f"Loading: {files[0].name}")
    with open(files[0], encoding="utf-8") as f:
        return _normalise(json.load(f))


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = FIG_DIR / f"{name}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {name}.png / .pdf")
    plt.close(fig)


# ── Figure 1 — Scenario Results ───────────────────────────────────────────────

def fig1_results(data: dict) -> None:
    results = data["results"]
    ids     = [r["scenario_id"] for r in results]
    descs   = [r["description"][:42] + "…" if len(r["description"]) > 42
               else r["description"] for r in results]
    passed  = [r["passed"] for r in results]
    colors  = [PASS_CLR if p else FAIL_CLR for p in passed]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    bars = ax.barh(ids[::-1], [1] * len(ids), color=colors[::-1],
                   edgecolor="white", linewidth=0.5, height=0.6)

    # Labels inside bars
    for i, (bar, r) in enumerate(zip(bars, results[::-1])):
        label = "PASS" if r["passed"] else "FAIL"
        ax.text(0.02, bar.get_y() + bar.get_height() / 2,
                f"{label}  —  {descs[len(results)-1-i]}",
                va="center", ha="left", fontsize=9,
                color="white", fontweight="bold")

    ax.set_xlim(0, 1)
    ax.set_xlabel("")
    ax.set_xticks([])
    ax.set_title("Leave Management Agent — Scenario Test Results",
                 fontsize=13, fontweight="bold", color=BU_NAVY, pad=12)

    meta = data["metadata"]
    ax.set_xlabel(
        f"Pass rate: {meta['passed']}/{meta['total_scenarios']} "
        f"({meta['pass_rate']*100:.0f}%)",
        fontsize=10, color=BU_NAVY,
    )

    pass_patch = mpatches.Patch(color=PASS_CLR, label="PASS")
    fail_patch = mpatches.Patch(color=FAIL_CLR, label="FAIL")
    ax.legend(handles=[pass_patch, fail_patch], loc="lower right", fontsize=9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color(BU_NAVY)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    save_fig(fig, "fig1_leave_results")


# ── Figure 2 — Policy Coverage Heatmap ───────────────────────────────────────

def fig2_policy_coverage(data: dict) -> None:
    results     = data["results"]
    all_rules   = sorted({
        rule for r in results for rule in r["policy_rules_tested"]
    })
    scenario_ids = [r["scenario_id"] for r in results]

    matrix = np.zeros((len(all_rules), len(scenario_ids)), dtype=int)
    for j, r in enumerate(results):
        for rule in r["policy_rules_tested"]:
            i = all_rules.index(rule)
            matrix[i, j] = 2 if r["passed"] else 1   # 2=tested+pass, 1=tested+fail

    rule_labels = [r.replace("_", " ").title() for r in all_rules]

    fig, ax = plt.subplots(figsize=(13, 4.5))
    cmap = plt.cm.colors.ListedColormap(["white", FAIL_CLR, PASS_CLR])
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=2, aspect="auto")

    ax.set_xticks(range(len(scenario_ids)))
    ax.set_xticklabels(scenario_ids, fontsize=9)
    ax.set_yticks(range(len(rule_labels)))
    ax.set_yticklabels(rule_labels, fontsize=9)

    # Cell annotations
    for i in range(len(all_rules)):
        for j in range(len(scenario_ids)):
            if matrix[i, j] > 0:
                ax.text(j, i, "✓" if matrix[i, j] == 2 else "✗",
                        ha="center", va="center", fontsize=11,
                        color="white", fontweight="bold")

    ax.set_title("Policy Coverage Matrix — Which Rules Each Scenario Tests",
                 fontsize=12, fontweight="bold", color=BU_NAVY, pad=10)
    ax.set_xlabel("Test Scenario", fontsize=10, color=BU_NAVY)
    ax.set_ylabel("Policy Rule", fontsize=10, color=BU_NAVY)

    # Grid lines
    ax.set_xticks(np.arange(-0.5, len(scenario_ids), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(all_rules), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    pass_p = mpatches.Patch(color=PASS_CLR, label="Tested — PASS")
    fail_p = mpatches.Patch(color=FAIL_CLR, label="Tested — FAIL")
    na_p   = mpatches.Patch(color="white", label="Not tested", ec="grey", lw=0.5)
    ax.legend(handles=[pass_p, fail_p, na_p], loc="upper right",
              bbox_to_anchor=(1.0, -0.12), ncol=3, fontsize=8)

    fig.patch.set_facecolor("white")
    fig.tight_layout()
    save_fig(fig, "fig2_leave_policy_coverage")


# ── Figure 3 — Entitlements + Summary ────────────────────────────────────────

def fig3_summary(data: dict) -> None:
    from src.db.models import LEAVE_ENTITLEMENTS, LEAVE_POLICY

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: entitlements bar chart grouped by status
    statuses   = list(LEAVE_ENTITLEMENTS.keys())
    leave_types = ["Annual", "Casual", "Sick", "Emergency"]
    colors_bar  = [BU_NAVY, BU_GOLD, PASS_CLR, "#6366F1"]
    x = np.arange(len(statuses))
    w = 0.18

    ax = axes[0]
    for i, (lt, col) in enumerate(zip(leave_types, colors_bar)):
        vals = [LEAVE_ENTITLEMENTS[s][lt] for s in statuses]
        ax.bar(x + i * w, vals, width=w, label=lt, color=col, edgecolor="white")

    ax.set_xticks(x + w * 1.5)
    ax.set_xticklabels(statuses, fontsize=9)
    ax.set_ylabel("Days per Year", fontsize=10)
    ax.set_title("Leave Entitlements by Employment Status",
                 fontsize=11, fontweight="bold", color=BU_NAVY)
    ax.legend(fontsize=8, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    # Right: scenario outcomes donut
    ax2  = axes[1]
    meta = data["metadata"]
    vals = [meta["passed"], meta["failed"]]
    lbls = [f"Pass ({meta['passed']})", f"Fail ({meta['failed']})"]
    clrs = [PASS_CLR, FAIL_CLR] if meta["failed"] > 0 else [PASS_CLR, NEUTRAL]
    if meta["failed"] == 0:
        lbls[1] = "All passed"

    wedges, texts, autotexts = ax2.pie(
        vals, labels=lbls, colors=clrs,
        autopct="%1.0f%%", startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        pctdistance=0.75,
    )
    for t in texts + autotexts:
        t.set_fontsize(10)
    # Donut hole
    centre = plt.Circle((0, 0), 0.55, fc="white")
    ax2.add_patch(centre)
    ax2.text(0, 0, f"{meta['pass_rate']*100:.0f}%\nPass Rate",
             ha="center", va="center", fontsize=13,
             fontweight="bold", color=BU_NAVY)
    ax2.set_title("Overall Evaluation Outcome",
                  fontsize=11, fontweight="bold", color=BU_NAVY)

    fig.suptitle("Leave Management Agent — Evaluation Summary",
                 fontsize=13, fontweight="bold", color=BU_NAVY, y=1.02)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    save_fig(fig, "fig3_leave_summary")


# ── Combined PDF ──────────────────────────────────────────────────────────────

def combined_pdf(data: dict) -> None:
    from matplotlib.backends.backend_pdf import PdfPages

    out = FIG_DIR / "leave_evaluation_all_figures.pdf"
    figs_order = ["fig1_leave_results", "fig2_leave_policy_coverage", "fig3_leave_summary"]

    with PdfPages(str(out)) as pdf:
        for name in figs_order:
            p = FIG_DIR / f"{name}.png"
            if p.exists():
                fig, ax = plt.subplots(figsize=(11.69, 8.27))
                img = plt.imread(str(p))
                ax.imshow(img)
                ax.axis("off")
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

    print(f"  Combined PDF: leave_evaluation_all_figures.pdf")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, default=None)
    args = parser.parse_args()

    data = load_latest(args.file)
    meta = data["metadata"]
    print(f"\n  Generating figures for: {meta['passed']}/{meta['total_scenarios']} "
          f"({meta['pass_rate']*100:.0f}% pass rate)")

    sys.path.insert(0, str(BASE_DIR))
    fig1_results(data)
    fig2_policy_coverage(data)
    fig3_summary(data)
    combined_pdf(data)
    print("\nDone.\n")


if __name__ == "__main__":
    main()
