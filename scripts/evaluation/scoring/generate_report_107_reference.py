"""
PDF reference report for the 107-pair scoring evaluation (few vs zero-shot).

Requires:
  python scripts/tools/build_scoring_107_reference_bundle.py
  python scripts/evaluation/scoring/visualize_107_reference_report.py

Output:
  evaluations/scoring/thesis_figures_107/scoring_evaluation_107_reference.pdf
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "evaluations" / "scoring" / "thesis_figures_107"
OUT_PDF = FIG_DIR / "scoring_evaluation_107_reference.pdf"
BUNDLE_DEFAULT = (
    ROOT / "evaluations" / "scoring" / "results" / "final_bundle" / "scoring_107_reference_bundle.json"
)

BU_NAVY = HexColor("#1B2A6B")
BU_GOLD = HexColor("#C9A84C")
BU_LIGHT = HexColor("#E8EBF5")

SECTIONS = ["basic_info", "skills", "experience", "education", "self_evaluation"]


def _para(text: str, style) -> Paragraph:
    return Paragraph(str(text), style)


def _table(rows, col_widths, style_cmds=None) -> Table:
    t = Table(rows, colWidths=col_widths)
    base = [
        ("BACKGROUND", (0, 0), (-1, 0), BU_NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [BU_LIGHT, colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if style_cmds:
        base += style_cmds
    t.setStyle(TableStyle(base))
    return t


def _img(name: str, width: float = 14 * cm) -> Image | None:
    # ReportLab embeds raster via PIL; use PNG exports from Matplotlib.
    p = FIG_DIR / f"{name}.png"
    if p.exists():
        return Image(str(p), width=width, height=width * 0.52)
    return None


def _num(v, digits: int = 4) -> str:
    try:
        x = float(v)
        if math.isnan(x) or math.isinf(x):
            return "N/A"
        return f"{x:.{digits}f}"
    except Exception:
        return "N/A"


def build_report(bundle: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2.5 * cm,
        bottomMargin=2.5 * cm,
    )
    styles = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, textColor=BU_NAVY, spaceAfter=6)
    H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, textColor=BU_NAVY, spaceAfter=4)
    BODY = ParagraphStyle("BODY", parent=styles["Normal"], fontSize=10, leading=15, spaceAfter=4)
    CAPTION = ParagraphStyle("CAPTION", parent=styles["Normal"], fontSize=9, textColor=colors.grey, alignment=1)

    few = bundle["few"]
    zero = bundle["zero"]
    ri_f = few.get("run_info", {})
    o_f = few["metrics"]["overall"]
    o_z = zero["metrics"]["overall"]
    m_f = few["metrics"]
    cs = bundle.get("consistency_summary") or {}

    story: list = []
    story += [
        Spacer(1, 1.2 * cm),
        _para("Bahria University, Islamabad", BODY),
        _para("Department of Computer Science", BODY),
        Spacer(1, 0.4 * cm),
        _para("Reference evaluation report (thesis support)", H1),
        _para("Resume Scoring Agent — 107 annotated pairs", H1),
        _para("Multi-Agent HR Recruitment System", BODY),
        Spacer(1, 0.25 * cm),
        HRFlowable(width="100%", thickness=2, color=BU_GOLD),
        Spacer(1, 0.25 * cm),
        _para("Author: Hassam Kafeel", BODY),
        _para(f"Generated: {date.today().isoformat()}", BODY),
        _para(f"Model: {ri_f.get('model', '')}", BODY),
        _para(
            "Dataset: <b>107 pairs</b>, all with ground truth produced or validated by "
            "<b>HR domain experts</b> for use in scoring evaluation.",
            BODY,
        ),
        _para(
            "Domain tables group results under <b>HR</b>, <b>IT</b>, and <b>Finance</b> "
            "recruitment categories.",
            BODY,
        ),
        PageBreak(),
    ]

    story += [
        _para("1. Few-shot vs zero-shot (headline metrics)", H1),
        _para(
            "The same 107 pairs were scored twice: once with few-shot retrieval enabled "
            "and once in zero-shot mode. The tables and figures use identical ground truth.",
            BODY,
        ),
        Spacer(1, 0.15 * cm),
    ]
    cmp_rows = [
        ["Metric", "Few-shot", "Zero-shot"],
        ["Pairs scored", str(o_f.get("n_scored")), str(o_z.get("n_scored"))],
        ["MAE (overall)", _num(o_f.get("mae")), _num(o_z.get("mae"))],
        ["ME (bias)", _num(o_f.get("me")), _num(o_z.get("me"))],
        ["RMSE", _num(o_f.get("rmse")), _num(o_z.get("rmse"))],
        ["Pearson r", _num(o_f.get("pearson_r")), _num(o_z.get("pearson_r"))],
        ["Exact fit %", f"{o_f.get('exact_fit_pct', 0):.1f}", f"{o_z.get('exact_fit_pct', 0):.1f}"],
        ["Within-1 fit %", f"{o_f.get('within1_fit_pct', 0):.1f}", f"{o_z.get('within1_fit_pct', 0):.1f}"],
    ]
    story.append(_table(cmp_rows, [6 * cm, 4 * cm, 4 * cm]))
    story.append(Spacer(1, 0.25 * cm))
    im = _img("fig107_1_overview_few_vs_zero")
    if im:
        story.append(im)
        story.append(_para("Figure 1: Few-shot vs zero-shot aggregate metrics (107 pairs).", CAPTION))
    story.append(PageBreak())

    story += [_para("2. Per-section MAE comparison", H1)]
    sec_rows = [["Section", "Few MAE", "Zero MAE"]]
    ps_f = m_f.get("per_section", {})
    ps_z = zero["metrics"].get("per_section", {})
    for sec in SECTIONS:
        sf, sz = ps_f.get(sec, {}), ps_z.get(sec, {})
        sec_rows.append(
            [
                sec.replace("_", " ").title(),
                f"{sf.get('mae', 0):.4f}",
                f"{sz.get('mae', 0):.4f}",
            ]
        )
    story.append(_table(sec_rows, [6 * cm, 4 * cm, 4 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    im = _img("fig107_2_section_mae_dual")
    if im:
        story.append(im)
        story.append(_para("Figure 2: Section-level MAE — few vs zero.", CAPTION))
    story.append(PageBreak())

    story += [_para("3. Fit-level confusion", H1)]
    im = _img("fig107_3_fit_confusion_dual")
    if im:
        story.append(im)
        story.append(_para("Figure 3: Confusion matrices (few-shot left, zero-shot right).", CAPTION))
    story.append(PageBreak())

    story += [_para("4. Domain performance (HR / IT / Finance)", H1)]
    pd_f = m_f.get("per_domain", {})
    pd_z = zero["metrics"].get("per_domain", {})
    dom_rows = [["Domain", "N", "Few MAE", "Few r", "Zero MAE", "Zero r"]]
    for dom in ("hr", "it", "finance"):
        if dom not in pd_f and dom not in pd_z:
            continue
        df, dz = pd_f.get(dom, {}), pd_z.get(dom, {})
        dom_rows.append(
            [
                dom.upper(),
                str(df.get("n", dz.get("n", 0))),
                _num(df.get("mae")),
                _num(df.get("pearson_r")),
                _num(dz.get("mae")),
                _num(dz.get("pearson_r")),
            ]
        )
    story.append(_table(dom_rows, [2.8 * cm, 1.8 * cm, 2.5 * cm, 2.2 * cm, 2.5 * cm, 2.2 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    im = _img("fig107_4_domain_macro_dual")
    if im:
        story.append(im)
        story.append(_para("Figure 4: MAE and Pearson r by domain (HR, IT, Finance).", CAPTION))
    story.append(PageBreak())

    story += [_para("5. Predicted vs ground-truth overall", H1)]
    im = _img("fig107_5_scatter_dual")
    if im:
        story.append(im)
        story.append(_para("Figure 5: Scatter plots — few-shot (left) and zero-shot (right).", CAPTION))
    story.append(PageBreak())

    story += [_para("6. Confidence note", H1)]
    story.append(
        _para(
            "Confidence is reported as a process-quality indicator (tool-coverage + retrieval usage), "
            "not as a direct accuracy guarantee. Mean confidence remained high in both modes; "
            "detailed confidence plots are omitted from this reference PDF.",
            BODY,
        )
    )
    story.append(PageBreak())

    story += [_para("7. Pair-type breakdown", H1)]
    im = _img("fig107_7_pair_type_dual")
    if im:
        story.append(im)
        story.append(_para("Figure 7: MAE by pair type (few vs zero).", CAPTION))
    story.append(PageBreak())

    story += [_para("8. Repeatability (separate 10-pair batch)", H1)]
    story.append(
        _para(
            "A dedicated consistency run executed <b>three</b> few-shot scoring calls per pair "
            "for ten pairs from the evaluation set (structured resume text input). "
            "Dispersion statistics below are <b>not</b> the same as the 107-pair headline MAE; "
            "they quantify run-to-run variance on the overall 0–10 score.",
            BODY,
        )
    )
    if cs:
        c_rows = [
            ["Statistic", "Value"],
            ["Pairs (consistency batch)", str(cs.get("n_pairs", ""))],
            ["Mean std (overall score)", str(cs.get("mean_std_overall_score", ""))],
            ["Median std", str(cs.get("median_std", ""))],
        ]
        story.append(_table(c_rows, [8 * cm, 5 * cm]))

    doc.build(story)
    print(f"  PDF saved to: {OUT_PDF}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=str, default=str(BUNDLE_DEFAULT))
    args = ap.parse_args()
    path = Path(args.bundle)
    if not path.exists():
        print("Run first: python scripts/tools/build_scoring_107_reference_bundle.py", file=sys.stderr)
        sys.exit(1)
    bundle = json.loads(path.read_text(encoding="utf-8"))
    print("Building 107-pair reference PDF...")
    build_report(bundle)


if __name__ == "__main__":
    main()
