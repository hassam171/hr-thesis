"""
Resume Scoring Agent — Evaluation Report Generator

Generates a structured PDF thesis report from the scoring evaluation JSON
and figures in evaluations/scoring/thesis_figures/.

Output:
    evaluations/scoring/thesis_figures/scoring_evaluation_report.pdf

Run AFTER evaluate_scoring_agent.py AND visualize_results.py:
    python scripts/evaluation/scoring/evaluate_scoring_agent.py
    python scripts/evaluation/scoring/visualize_results.py
    python scripts/evaluation/scoring/generate_report.py

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable, Image, PageBreak, Paragraph, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)

BASE_DIR = Path(__file__).resolve().parents[3]
EVAL_DIR = BASE_DIR / "evaluations" / "scoring"
FIG_DIR  = EVAL_DIR / "thesis_figures"
OUT_PDF  = FIG_DIR / "scoring_evaluation_report.pdf"

BU_NAVY  = HexColor("#1B2A6B")
BU_GOLD  = HexColor("#C9A84C")
BU_LIGHT = HexColor("#E8EBF5")
BU_GREEN = HexColor("#16A34A")
BU_RED   = HexColor("#DC2626")

SECTIONS = ["basic_info", "skills", "experience", "education", "self_evaluation"]


# ── data loading ───────────────────────────────────────────────────────────────

def _load_latest(file_path: str | None = None) -> dict:
    if file_path:
        with open(file_path, encoding="utf-8") as f:
            return json.load(f)
    candidates = sorted(EVAL_DIR.glob("scoring_eval_*.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No scoring_eval_*.json found in {EVAL_DIR}")
    with open(candidates[-1], encoding="utf-8") as f:
        return json.load(f)


# ── helpers ───────────────────────────────────────────────────────────────────

def _para(text: str, style) -> Paragraph:
    return Paragraph(str(text), style)


def _table(rows, col_widths, style_cmds=None) -> Table:
    t = Table(rows, colWidths=col_widths)
    base = [
        ("BACKGROUND", (0, 0), (-1, 0), BU_NAVY),
        ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
        ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",   (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [BU_LIGHT, colors.white]),
        ("GRID",       (0, 0), (-1, -1), 0.4, colors.grey),
        ("ALIGN",      (1, 0), (-1, -1), "CENTER"),
        ("ALIGN",      (0, 0), (0, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if style_cmds:
        base += style_cmds
    t.setStyle(TableStyle(base))
    return t


def _img(name: str, width: float = 14 * cm) -> Image | None:
    for ext in ("pdf", "png"):
        p = FIG_DIR / f"{name}.{ext}"
        if p.exists():
            return Image(str(p), width=width, height=width * 0.55)
    return None


# ── report builder ────────────────────────────────────────────────────────────

def build_report(data: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4,
                            leftMargin=2.2*cm, rightMargin=2.2*cm,
                            topMargin=2.5*cm, bottomMargin=2.5*cm)
    styles = getSampleStyleSheet()

    H1 = ParagraphStyle("H1", parent=styles["Heading1"],
                        fontSize=16, textColor=BU_NAVY, spaceAfter=6)
    H2 = ParagraphStyle("H2", parent=styles["Heading2"],
                        fontSize=13, textColor=BU_NAVY, spaceAfter=4)
    H3 = ParagraphStyle("H3", parent=styles["Heading3"],
                        fontSize=11, textColor=BU_NAVY, spaceAfter=2)
    BODY = ParagraphStyle("BODY", parent=styles["Normal"],
                          fontSize=10, leading=15, spaceAfter=4)
    CAPTION = ParagraphStyle("CAPTION", parent=styles["Normal"],
                             fontSize=9, textColor=colors.grey, alignment=1)

    story = []
    ri = data.get("run_info", {})
    m  = data.get("metrics", {})
    o  = m.get("overall", {})

    # ── title page ─────────────────────────────────────────────────────────────
    story += [
        Spacer(1, 1.5*cm),
        _para("Bahria University, Islamabad", BODY),
        _para("Department of Computer Science", BODY),
        Spacer(1, 0.5*cm),
        _para("Evaluation Report", H1),
        _para("Resume Scoring Agent", H1),
        _para("Multi-Agent HR Recruitment System", BODY),
        Spacer(1, 0.3*cm),
        HRFlowable(width="100%", thickness=2, color=BU_GOLD),
        Spacer(1, 0.3*cm),
        _para(f"Author: Hassam Kafeel", BODY),
        _para(f"Date: {date.today().isoformat()}", BODY),
        _para(f"Model: {ri.get('model', 'llama-3.3-70b-versatile')}", BODY),
        _para(f"Pairs evaluated: {o.get('n_scored', '?')} / {o.get('n_total', '?')}", BODY),
        _para(f"Failures: {o.get('n_failed', '?')}  ({o.get('failure_rate', '?')}%)", BODY),
        _para(f"Evaluation mode: {ri.get('mode', '?')}", BODY),
        PageBreak(),
    ]

    # ── section 1: aggregate metrics ──────────────────────────────────────────
    story += [
        _para("1. Aggregate Scoring Metrics", H1),
        _para(
            "The scoring agent was evaluated on human-annotated ground-truth pairs "
            "covering three domains (Finance, HR, IT) with matched and mismatched "
            "resume–JD combinations. Primary metrics: MAE (magnitude of deviation "
            "from GT score), ME (signed bias), RMSE, Pearson correlation, and "
            "fit-level classification accuracy.",
            BODY,
        ),
        Spacer(1, 0.2*cm),
    ]

    overview_rows = [
        ["Metric", "Value", "Interpretation"],
        ["MAE (overall score)",    f"{o.get('mae', 0):.4f}",  "Lower is better — avg absolute deviation from GT"],
        ["ME (bias)",              f"{o.get('me', 0):+.4f}",  "+ = agent overscores, − = underscores"],
        ["RMSE",                   f"{o.get('rmse', 0):.4f}", "Penalises large errors more than MAE"],
        ["Pearson r",              f"{o.get('pearson_r', 0):.4f}", "Ranking correlation with GT (1.0 = perfect)"],
        ["Exact fit match",        f"{o.get('exact_fit_pct', 0):.1f}%",  "Fit level exactly matches GT"],
        ["Fit within 1 band",      f"{o.get('within1_fit_pct', 0):.1f}%", "Fit level ≤ 1 band away from GT"],
        ["University tier match",  f"{o.get('tier_match_pct', 0):.1f}%",  "Tier classification matches GT"],
        ["Avg confidence",         f"{o.get('avg_confidence', 0):.4f}",   "Agent self-reported confidence (0–1)"],
    ]
    story.append(_table(overview_rows, [6.5*cm, 2.5*cm, 8.0*cm]))
    story.append(Spacer(1, 0.3*cm))

    img = _img("fig1_scoring_overview")
    if img:
        story.append(img)
        story.append(_para("Figure 1: Aggregate evaluation metrics summary.", CAPTION))
    story.append(PageBreak())

    # ── section 2: per-section ────────────────────────────────────────────────
    story += [_para("2. Per-Section Error Analysis", H1)]
    story.append(_para(
        "Each of the five resume sections (basic_info, skills, experience, education, "
        "self_evaluation) is scored independently, with the score bounded by the "
        "section weight retrieved from ChromaDB. Section-level MAE reveals where the "
        "agent is most and least reliable.",
        BODY,
    ))

    ps = m.get("per_section", {})
    sec_rows = [["Section", "MAE", "ME (bias)", "Pearson r"]]
    for sec in SECTIONS:
        sm = ps.get(sec, {})
        sec_rows.append([
            sec.replace("_", " ").title(),
            f"{sm.get('mae', 0):.4f}",
            f"{sm.get('me', 0):+.4f}",
            f"{sm.get('pearson_r', 0):.4f}",
        ])
    story.append(_table(sec_rows, [5.5*cm, 3*cm, 3*cm, 3*cm]))
    story.append(Spacer(1, 0.3*cm))

    img = _img("fig2_section_mae")
    if img:
        story.append(img)
        story.append(_para("Figure 2: Per-section MAE and mean error (bias).", CAPTION))
    story.append(PageBreak())

    # ── section 3: fit level classification ───────────────────────────────────
    story += [_para("3. Fit Level Classification", H1)]
    story.append(_para(
        "The agent classifies each candidate into one of five fit levels: "
        "Poor Fit, Weak Fit, Moderate Fit, Good Fit, Excellent Fit. "
        "Classification accuracy is measured as exact match and within-1-band match.",
        BODY,
    ))

    img = _img("fig3_fit_confusion")
    if img:
        story.append(img)
        story.append(_para("Figure 3: Confusion matrix — predicted vs ground-truth fit level.", CAPTION))
    story.append(PageBreak())

    # ── section 4: domain analysis ────────────────────────────────────────────
    story += [_para("4. Domain-Wise Performance", H1)]
    story.append(_para(
        "The 66 evaluation pairs span three HR recruitment domains: Finance, HR, and IT. "
        "Consistent performance across domains validates that the agent generalises "
        "beyond its training domain distribution.",
        BODY,
    ))

    pd = m.get("per_domain", {})
    domain_rows = [["Domain", "N Pairs", "MAE", "Pearson r", "Exact Fit %"]]
    for dom, dm in pd.items():
        domain_rows.append([
            dom.upper(),
            str(dm.get("n", 0)),
            f"{dm.get('mae', 0):.4f}",
            f"{dm.get('pearson_r', 0):.4f}",
            f"{dm.get('exact_fit_pct', 0):.1f}%",
        ])
    story.append(_table(domain_rows, [4*cm, 2.5*cm, 3*cm, 3*cm, 3.5*cm]))
    story.append(Spacer(1, 0.3*cm))

    img = _img("fig4_domain_comparison")
    if img:
        story.append(img)
        story.append(_para("Figure 4: MAE and Pearson r broken down by domain.", CAPTION))
    story.append(PageBreak())

    # ── section 5: scatter ────────────────────────────────────────────────────
    story += [_para("5. Predicted vs Ground Truth Scatter", H1)]
    story.append(_para(
        "A scatter plot of predicted vs ground-truth overall scores reveals the "
        "distribution of errors and whether the agent maintains ordinal ranking "
        "(Pearson r) even when absolute scores differ.",
        BODY,
    ))

    img = _img("fig5_scatter_overall")
    if img:
        story.append(img)
        story.append(_para("Figure 5: Predicted vs GT overall scores. Dashed line = perfect prediction.", CAPTION))
    story.append(PageBreak())

    # ── section 6: confidence ─────────────────────────────────────────────────
    story += [_para("6. Confidence Score Analysis", H1)]
    story.append(_para(
        "Confidence is computed from four signals: (S1) tool coverage — all scorers "
        "and weight retrieval called; (S2) attempts — penalised for retries; "
        "(S3) context richness — JD requirements and few-shot examples available; "
        "(S4) learning signal — scoring_examples found in ChromaDB. High confidence "
        "should correlate with lower MAE.",
        BODY,
    ))

    tb = m.get("tool_behaviour", {})
    conf_rows = [
        ["Metric", "Value"],
        ["Avg confidence",             f"{tb.get('avg_confidence', 0):.4f}"],
        ["High / Very High confidence", f"{tb.get('high_confidence_pct', 0):.1f}%"],
        ["Few-shot examples used",     f"{tb.get('few_shot_used_pct', 0):.1f}%"],
        ["ChromaDB weights used",      f"{tb.get('chromadb_weights_pct', 0):.1f}%"],
    ]
    story.append(_table(conf_rows, [9*cm, 5*cm]))
    story.append(Spacer(1, 0.3*cm))

    img = _img("fig6_confidence_dist")
    if img:
        story.append(img)
        story.append(_para("Figure 6: Confidence level distribution and score histogram.", CAPTION))
    story.append(PageBreak())

    # ── section 7: matched vs mismatched ──────────────────────────────────────
    story += [_para("7. Matched vs Mismatched Pairs", H1)]
    story.append(_para(
        "Matched pairs test the agent's ability to score strong fits accurately. "
        "Mismatched pairs (same resume, different-domain JD) test whether the agent "
        "correctly identifies poor fits and does not hallucinate irrelevant skills. "
        "A well-calibrated agent should show lower MAE on matched pairs.",
        BODY,
    ))

    ppt = m.get("per_pair_type", {})
    type_rows = [["Pair Type", "N", "MAE", "Pearson r"]]
    for pt, pm in ppt.items():
        type_rows.append([pt.replace("_", " ").title(), str(pm["n"]),
                          f"{pm['mae']:.4f}", f"{pm['pearson_r']:.4f}"])
    story.append(_table(type_rows, [5*cm, 2.5*cm, 3*cm, 3*cm]))
    story.append(Spacer(1, 0.3*cm))

    img = _img("fig7_pair_type")
    if img:
        story.append(img)
        story.append(_para("Figure 7: MAE and Pearson r for matched vs mismatched pairs.", CAPTION))
    story.append(PageBreak())

    # ── section 8: per-pair sample ────────────────────────────────────────────
    story += [_para("8. Worst 10 Pairs by Absolute Error", H1)]
    story.append(_para(
        "The table below shows the 10 pairs where the agent deviated most from "
        "the ground-truth overall score, to identify systematic failure patterns.",
        BODY,
    ))

    per_pair = [
        p for p in data.get("per_pair", [])
        if p.get("pred_overall") is not None and p.get("gt_overall") is not None
    ]
    per_pair.sort(key=lambda p: abs(p["pred_overall"] - p["gt_overall"]), reverse=True)
    worst = per_pair[:10]

    worst_rows = [["Pair ID", "GT", "Pred", "Error", "GT Fit", "Pred Fit"]]
    for p in worst:
        err = p["pred_overall"] - p["gt_overall"]
        worst_rows.append([
            p["pair_id"],
            f"{p['gt_overall']:.1f}",
            f"{p['pred_overall']:.1f}",
            f"{err:+.1f}",
            p.get("gt_fit", "?"),
            p.get("pred_fit_level", "?"),
        ])
    story.append(_table(worst_rows,
                        [2.5*cm, 1.8*cm, 1.8*cm, 1.8*cm, 4.5*cm, 4.5*cm],
                        [("TEXTCOLOR", (3, 1), (3, -1), BU_RED)]))
    story.append(PageBreak())

    # ── section 9: summary ─────────────────────────────────────────────────────
    story += [_para("9. Summary & Thesis Contribution", H1)]

    mae_val = o.get("mae", 0)
    r_val   = o.get("pearson_r", 0)
    exact   = o.get("exact_fit_pct", 0)
    w1      = o.get("within1_fit_pct", 0)

    story.append(_para(
        f"The Resume Scoring Agent achieves a mean absolute error of {mae_val:.4f} points "
        f"(out of 10.0) on the 66-pair human-annotated benchmark, with a Pearson r of {r_val:.4f} "
        f"confirming strong ordinal ranking ability. Fit-level classification is exact in "
        f"{exact:.1f}% of cases and within one band in {w1:.1f}% of cases, demonstrating "
        f"practical usefulness for HR screening.",
        BODY,
    ))
    story.append(_para(
        "The agent's key architectural contributions are: (1) a retrieval-augmented weight "
        "assignment step that adapts scoring criteria to each job description without "
        "retraining; (2) a Pakistani university tier system that contextualises education "
        "scoring for the local market; (3) a human-in-the-loop feedback mechanism that "
        "writes HR corrections back to ChromaDB as few-shot calibration examples, enabling "
        "continuous improvement without fine-tuning.",
        BODY,
    ))

    doc.build(story)
    print(f"  PDF saved to: {OUT_PDF}")


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scoring evaluation report PDF")
    parser.add_argument("--file", default=None, help="Path to scoring_eval_*.json")
    args = parser.parse_args()

    print("\nLoading evaluation data...")
    data = _load_latest(args.file)

    ri = data.get("run_info", {})
    print(f"  Loaded: {ri.get('n_pairs', '?')} pairs  model={ri.get('model', '?')}")
    print(f"  Building PDF report...")

    build_report(data)


if __name__ == "__main__":
    main()
