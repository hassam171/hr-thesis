"""
Evaluation Report Generator — Weight Assignment Agent

Generates a structured PDF thesis report from the latest evaluation results JSON
and the figures in evaluations/weight_assignment/thesis_figures/.

Output:
    evaluations/weight_assignment/thesis_figures/evaluation_report.pdf

Run AFTER evaluate_weight_agent.py AND visualize_evaluation_results.py:
    python scripts/evaluate_weight_agent.py
    python scripts/visualize_evaluation_results.py
    python scripts/generate_evaluation_report.py

    python scripts/generate_evaluation_report.py --file path/to/results.json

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

BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = BASE_DIR / "evaluations" / "weight_assignment"
FIG_DIR  = EVAL_DIR / "thesis_figures"
OUT_PDF  = FIG_DIR / "evaluation_report.pdf"

# Bahria University colour scheme
BU_NAVY  = HexColor("#1B2A6B")
BU_GOLD  = HexColor("#C9A84C")
BU_LIGHT = HexColor("#E8EBF5")
BU_WARN  = HexColor("#DC2626")

SECTIONS = ["basic_info", "skills", "experience", "education", "self_evaluation"]
LABELS   = ["Basic Info", "Skills", "Experience", "Education", "Self-Eval"]
SENIORITY_ORDER = ["entry", "mid", "senior"]
DOMAIN_DISPLAY  = {
    "computer_vision": "Computer Vision",
    "finance":         "Finance",
    "hr":              "HR",
    "mern_stack":      "MERN Stack",
    "python":          "Python",
}


# ── helpers ───────────────────────────────────────────────────────────────────

def load_latest(path: Path | None = None) -> dict:
    if path:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    files = sorted(EVAL_DIR.glob("weight_eval_*.json"), reverse=True)
    if not files:
        # fallback to old naming
        files = sorted(EVAL_DIR.glob("results_*.json"), reverse=True)
    if not files:
        print("ERROR: No evaluation JSON found in", EVAL_DIR)
        sys.exit(1)
    print(f"Loading: {files[0].name}")
    with open(files[0], encoding="utf-8") as f:
        return json.load(f)


def build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    s = {}
    s["title"] = ParagraphStyle(
        "RTitle", parent=base["Title"],
        textColor=BU_NAVY, fontSize=22, spaceAfter=6, leading=28,
    )
    s["subtitle"] = ParagraphStyle(
        "RSubtitle", parent=base["Normal"],
        textColor=BU_GOLD, fontSize=13, spaceAfter=4,
    )
    s["meta"] = ParagraphStyle(
        "RMeta", parent=base["Normal"],
        textColor=colors.grey, fontSize=9, spaceAfter=3,
    )
    s["h1"] = ParagraphStyle(
        "RH1", parent=base["Heading1"],
        textColor=BU_NAVY, fontSize=15, spaceBefore=16, spaceAfter=6,
    )
    s["h2"] = ParagraphStyle(
        "RH2", parent=base["Heading2"],
        textColor=BU_NAVY, fontSize=12, spaceBefore=10, spaceAfter=4,
    )
    s["body"] = ParagraphStyle(
        "RBody", parent=base["Normal"],
        fontSize=10, leading=15, spaceAfter=7, textColor=colors.black,
    )
    s["bullet"] = ParagraphStyle(
        "RBullet", parent=base["Normal"],
        fontSize=10, leading=15, spaceAfter=4,
        leftIndent=16, firstLineIndent=-12, textColor=colors.black,
    )
    s["caption"] = ParagraphStyle(
        "RCaption", parent=base["Normal"],
        fontSize=8.5, leading=12, textColor=colors.grey,
        fontName="Helvetica-Oblique", spaceAfter=10,
    )
    s["formula"] = ParagraphStyle(
        "RFormula", parent=base["Normal"],
        fontSize=10, leading=14, leftIndent=28,
        fontName="Courier", spaceAfter=6, textColor=colors.black,
    )
    s["warn"] = ParagraphStyle(
        "RWarn", parent=base["Normal"],
        fontSize=9, textColor=BU_WARN, spaceAfter=4,
    )
    return s


def gold_rule() -> HRFlowable:
    return HRFlowable(width="100%", thickness=1.5, color=BU_GOLD, spaceAfter=8, spaceBefore=2)


def section_heading(text: str, styles: dict) -> list:
    return [Paragraph(text, styles["h1"]), gold_rule()]


def embed_figure(name: str, styles: dict, width_cm: float = 14.5) -> object:
    path = FIG_DIR / f"{name}.png"
    if path.exists():
        return Image(str(path), width=width_cm * cm,
                     height=width_cm * cm * 0.56, kind="proportional")
    return Paragraph(
        f"[Figure not available: {name}.png — run visualize_evaluation_results.py first]",
        styles["caption"],
    )


def _std_table_style(n_data_rows: int, highlight_last: bool = True) -> TableStyle:
    cmds = [
        # Header
        ("BACKGROUND",   (0, 0), (-1, 0),  BU_NAVY),
        ("TEXTCOLOR",    (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",     (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, 0),  9),
        ("ALIGN",        (0, 0), (-1, 0),  "CENTER"),
        # Body
        ("FONTSIZE",     (0, 1), (-1, -1), 9),
        ("FONTNAME",     (0, 1), (-1, -1), "Helvetica"),
        ("ALIGN",        (0, 1), (-1, -1), "CENTER"),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ("GRID",         (0, 0), (-1, -1), 0.4, HexColor("#CBD5E1")),
    ]
    for i in range(1, n_data_rows + 1):
        bg = BU_LIGHT if i % 2 == 1 else colors.white
        cmds.append(("BACKGROUND", (0, i), (-1, i), bg))
    if highlight_last and n_data_rows > 0:
        last = n_data_rows
        cmds += [
            ("BACKGROUND", (0, last), (-1, last), BU_GOLD),
            ("TEXTCOLOR",  (0, last), (-1, last), BU_NAVY),
            ("FONTNAME",   (0, last), (-1, last), "Helvetica-Bold"),
        ]
    return TableStyle(cmds)


def _metrics_rows(metrics: dict, include_overall: bool = True) -> list[list]:
    """Build table rows for a metrics dict {section: {mae, me, pearson_r}}."""
    rows = [["Section", "MAE ↓", "ME (Bias)", "Pearson r ↑"]]
    for sec, lbl in zip(SECTIONS, LABELS):
        m = metrics.get(sec, {})
        rows.append([
            lbl,
            f"{m.get('mae', float('nan')):.4f}",
            f"{m.get('me', float('nan')):+.4f}",
            f"{m.get('pearson_r', float('nan')):.4f}",
        ])
    if include_overall:
        m = metrics.get("overall", {})
        rows.append([
            "OVERALL",
            f"{m.get('mae', float('nan')):.4f}",
            f"{m.get('me', float('nan')):+.4f}",
            f"{m.get('pearson_r', float('nan')):.4f}",
        ])
    return rows


def _make_metrics_table(rows: list[list]) -> Table:
    col_widths = [3.8 * cm, 2.5 * cm, 2.8 * cm, 2.8 * cm]
    t = Table(rows, colWidths=col_widths)
    t.setStyle(_std_table_style(len(rows) - 1))
    return t


# ── document sections ─────────────────────────────────────────────────────────

def build_title_page(data: dict, styles: dict) -> list:
    meta = data["metadata"]
    story = [
        Spacer(1, 1.2 * cm),
        Paragraph("Weight Assignment Agent", styles["title"]),
        Paragraph("Evaluation Report", styles["title"]),
        Spacer(1, 0.3 * cm),
        gold_rule(),
        Spacer(1, 0.2 * cm),
        Paragraph("MS Data Science Thesis  |  Bahria University AI Center", styles["subtitle"]),
        Spacer(1, 0.4 * cm),
        Paragraph("Author: Hassam Kafeel", styles["meta"]),
        Paragraph(f"Generated: {date.today().strftime('%d %B %Y')}", styles["meta"]),
        Paragraph(f"Model: {meta['model']}  |  Relevance threshold: {meta['threshold']}", styles["meta"]),
        Paragraph(
            f"Test set: {meta['test_set_size']} JDs  |  "
            f"Successful: {meta['successful']}  |  "
            f"Failed: {meta['failed']}  |  "
            f"Total time: {meta['total_elapsed_s']:.0f}s ({meta['total_elapsed_s']/3600:.1f}h)",
            styles["meta"],
        ),
        Spacer(1, 0.6 * cm),
        Paragraph(
            "This report documents the evaluation of the Weight Assignment Agent — a "
            "few-shot retrieval-augmented LLM agent that assigns importance weights to "
            "sections of a job description (JD) for the purpose of candidate resume "
            "screening. The agent is evaluated against human-annotated ground-truth "
            "weights on 20 held-out test JDs spanning five domains and three seniority "
            "levels.",
            styles["body"],
        ),
        Spacer(1, 0.5 * cm),
        Paragraph("Contents", styles["h2"]),
        gold_rule(),
    ]
    contents = [
        "1. Evaluation Setup",
        "2. Metric Definitions",
        "3. Overall Results",
        "4. Per-Domain Results",
        "5. Per-Seniority Results",
        "6. Few-Shot Domain Match Analysis",
        "7. Key Findings",
    ]
    for item in contents:
        story.append(Paragraph(f"\u2022  {item}", styles["bullet"]))
    return story


def build_evaluation_setup(data: dict, styles: dict) -> list:
    story = section_heading("1. Evaluation Setup", styles)
    story.append(Paragraph(
        "The Weight Assignment Agent uses a few-shot retrieval-augmented generation "
        "(RAG) approach. When given a job description, it queries a ChromaDB vector "
        "store to retrieve the three most semantically similar examples from a pool of "
        "15 human-annotated few-shot JDs. These retrieved examples — along with the "
        "JD under analysis — are passed to <b>llama3:8b</b> (served locally via Ollama) "
        "with a structured system prompt. The model returns a JSON object with five "
        "weight values summing to exactly 10.0.",
        styles["body"],
    ))
    story.append(Paragraph(
        "The <b>test set</b> consists of 20 JDs that were held out from the few-shot "
        "pool. Ground-truth weights were manually annotated by the thesis author "
        "following a structured rubric. The agent never saw these ground-truth weights "
        "during inference — it only received the raw JD text.",
        styles["body"],
    ))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("Test Set Distribution", styles["h2"]))

    # Domain × seniority distribution table (static, known structure)
    dist_rows = [
        ["Domain", "Entry", "Mid", "Senior", "Total"],
        ["MERN Stack",      "1", "2", "1", "4"],
        ["Python",          "1", "2", "1", "4"],
        ["Computer Vision", "0", "2", "2", "4"],
        ["HR",              "1", "2", "1", "4"],
        ["Finance",         "1", "1", "1", "3*"],
        ["Total",           "4", "9", "6", "19†"],
    ]
    col_widths = [4.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm]
    dist_table = Table(dist_rows, colWidths=col_widths)
    dist_table.setStyle(_std_table_style(len(dist_rows) - 2, highlight_last=False))
    # Bold totals row
    dist_table.setStyle(TableStyle([
        ("FONTNAME",   (0, len(dist_rows)-1), (-1, len(dist_rows)-1), "Helvetica-Bold"),
        ("BACKGROUND", (0, len(dist_rows)-1), (-1, len(dist_rows)-1), BU_LIGHT),
    ]))
    story.append(dist_table)
    story.append(Paragraph(
        "* jd_022 (Finance senior) failed after 5 attempts — excluded from metrics. "
        "† Total successful = 19.",
        styles["caption"],
    ))
    return story


def build_metric_definitions(styles: dict) -> list:
    story = section_heading("2. Metric Definitions", styles)
    story.append(Paragraph(
        "All metrics are computed per resume section (basic_info, skills, experience, "
        "education, self_evaluation) and aggregated overall. Weights are continuous "
        "values in the range [0.5, 5.0], summing to 10.0.",
        styles["body"],
    ))

    defs = [
        (
            "Mean Absolute Error (MAE) — lower is better",
            "MAE = (1/n) \u00d7 \u03a3 |predicted_i \u2212 ground_truth_i|",
            "Measures the average magnitude of the agent's deviation from the human "
            "annotator's weights, regardless of direction. An MAE of 0.5 means the "
            "agent is off by half a weight point on average. This is the primary "
            "accuracy metric for the thesis evaluation.",
        ),
        (
            "Mean Error (ME) — measures directional bias",
            "ME = (1/n) \u00d7 \u03a3 (predicted_i \u2212 ground_truth_i)",
            "Signed version of MAE. A positive ME indicates systematic "
            "over-assignment (the agent gives higher weights than the human annotator). "
            "A negative ME indicates under-assignment. A value near 0 means the agent "
            "has no systematic bias even if individual predictions vary.",
        ),
        (
            "Pearson Correlation Coefficient (r) — higher is better",
            "r = cov(predicted, ground_truth) / (\u03c3_pred \u00d7 \u03c3_gt)",
            "Measures the linear ranking consistency between the agent's weights and "
            "the ground truth across all test JDs. A value of r = 1.0 means perfect "
            "linear agreement; r = 0.9+ is considered excellent. Note: when a section "
            "has near-zero variance in ground truth values (e.g., basic_info is 0.5 for "
            "almost all technical JDs), Pearson r is undefined (NaN) and not reported.",
        ),
    ]
    for heading, formula, explanation in defs:
        story.append(Paragraph(heading, styles["h2"]))
        story.append(Paragraph(formula, styles["formula"]))
        story.append(Paragraph(explanation, styles["body"]))

    return story


def build_overall_results(data: dict, styles: dict) -> list:
    story = section_heading("3. Overall Results", styles)
    meta    = data["metadata"]
    metrics = data["metrics"]
    overall = metrics["overall"]

    # Interpretation
    r   = overall["pearson_r"]
    mae = overall["mae"]
    if r >= 0.90:
        interp = "Excellent ranking consistency"
    elif r >= 0.75:
        interp = "Good ranking consistency"
    elif r >= 0.60:
        interp = "Moderate ranking consistency"
    else:
        interp = "Weak ranking consistency — review prompts"

    bias_dir = "over-assignment" if overall["me"] > 0.02 else (
               "under-assignment" if overall["me"] < -0.02 else "no significant bias"
    )

    story.append(Paragraph(
        f"Across {meta['successful']} successfully evaluated JDs, the agent achieved an "
        f"overall MAE of <b>{mae:.4f}</b> weight points and a Pearson r of <b>{r:.4f}</b> "
        f"({interp}). The overall mean error (ME) of {overall['me']:+.4f} indicates "
        f"{bias_dir} at the aggregate level.",
        styles["body"],
    ))

    story.append(_make_metrics_table(_metrics_rows(metrics)))
    story.append(Paragraph(
        "MAE: average |predicted − ground truth| per section. "
        "ME: positive = over-assignment, negative = under-assignment. "
        "Pearson r: ranking consistency (NaN when ground truth has near-zero variance).",
        styles["caption"],
    ))
    story.append(Spacer(1, 0.3 * cm))
    story.append(embed_figure("fig2_mae", styles))
    story.append(Paragraph("Figure 2: MAE per resume section. Dashed line = overall MAE.", styles["caption"]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(embed_figure("fig3_bias", styles))
    story.append(Paragraph("Figure 3: Signed bias (ME) per section. Red = over-assignment, Blue = under-assignment.", styles["caption"]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(embed_figure("fig5_scatter", styles, width_cm=15.5))
    story.append(Paragraph("Figure 5: Predicted vs ground-truth weights for all 5 sections. Points on the diagonal = perfect prediction.", styles["caption"]))
    return story


def build_domain_results(data: dict, styles: dict) -> list:
    story = section_heading("4. Per-Domain Results", styles)
    dm = data.get("domain_metrics", {})

    if not dm:
        story.append(Paragraph("Domain metrics not available — re-run evaluate_weight_agent.py.", styles["warn"]))
        return story

    story.append(Paragraph(
        "The test set covers five job domains, with 3–4 JDs per domain. "
        "Per-domain metrics reveal which types of job descriptions the agent "
        "handles more or less accurately. This is a key thesis finding: "
        "domains with more varied weight distributions (e.g., technical vs. "
        "non-technical) may show higher or lower error rates.",
        styles["body"],
    ))

    for domain in sorted(dm.keys()):
        info = dm[domain]
        label = DOMAIN_DISPLAY.get(domain, domain)
        story.append(Paragraph(f"{label}  (n = {info['n']})", styles["h2"]))
        rows = _metrics_rows(info["metrics"])
        story.append(_make_metrics_table(rows))
        story.append(Spacer(1, 0.15 * cm))

    story.append(Spacer(1, 0.3 * cm))
    story.append(embed_figure("fig7_domain", styles))
    story.append(Paragraph(
        "Figure 7: (a) Overall MAE per domain. (b) MAE heatmap — each cell shows MAE "
        "for one section within one domain. Darker = higher error.",
        styles["caption"],
    ))

    # Which domain performed best/worst?
    domain_overall_maes = {d: dm[d]["metrics"]["overall"]["mae"] for d in dm}
    best_d  = min(domain_overall_maes, key=domain_overall_maes.get)
    worst_d = max(domain_overall_maes, key=domain_overall_maes.get)
    story.append(Paragraph(
        f"<b>Best-performing domain:</b> {DOMAIN_DISPLAY.get(best_d, best_d)} "
        f"(overall MAE = {domain_overall_maes[best_d]:.4f}). "
        f"<b>Most challenging domain:</b> {DOMAIN_DISPLAY.get(worst_d, worst_d)} "
        f"(overall MAE = {domain_overall_maes[worst_d]:.4f}).",
        styles["body"],
    ))
    return story


def build_seniority_results(data: dict, styles: dict) -> list:
    story = section_heading("5. Per-Seniority Results", styles)
    sm = data.get("seniority_metrics", {})

    if not sm:
        story.append(Paragraph("Seniority metrics not available — re-run evaluate_weight_agent.py.", styles["warn"]))
        return story

    story.append(Paragraph(
        "The test set spans three seniority levels: entry (0–2 years), mid (3–5 years), "
        "and senior (5+ years). Seniority significantly affects the expected weight "
        "distribution — for example, education receives higher weight for entry-level "
        "roles while experience dominates at the senior level. This analysis reveals "
        "whether the agent correctly captures these seniority-specific patterns.",
        styles["body"],
    ))

    seniority_labels = {"entry": "Entry-Level", "mid": "Mid-Level", "senior": "Senior"}
    for sen in SENIORITY_ORDER:
        if sen not in sm:
            continue
        info = sm[sen]
        story.append(Paragraph(f"{seniority_labels[sen]}  (n = {info['n']})", styles["h2"]))
        rows = _metrics_rows(info["metrics"])
        story.append(_make_metrics_table(rows))
        story.append(Spacer(1, 0.15 * cm))

    story.append(Spacer(1, 0.3 * cm))
    story.append(embed_figure("fig8_seniority", styles))
    story.append(Paragraph(
        "Figure 8: Grouped bar chart of per-section MAE by seniority level. "
        "The dark line shows overall MAE per level.",
        styles["caption"],
    ))

    sen_overall_maes = {s: sm[s]["metrics"]["overall"]["mae"] for s in sm}
    best_s  = min(sen_overall_maes, key=sen_overall_maes.get)
    worst_s = max(sen_overall_maes, key=sen_overall_maes.get)
    story.append(Paragraph(
        f"<b>Most accurate seniority level:</b> {seniority_labels.get(best_s, best_s)} "
        f"(MAE = {sen_overall_maes[best_s]:.4f}). "
        f"<b>Most challenging:</b> {seniority_labels.get(worst_s, worst_s)} "
        f"(MAE = {sen_overall_maes[worst_s]:.4f}).",
        styles["body"],
    ))
    return story


def build_fewshot_analysis(data: dict, styles: dict) -> list:
    story = section_heading("6. Few-Shot Domain Match Analysis", styles)
    fq = data.get("fewshot_quality", {})

    if not fq:
        story.append(Paragraph("Few-shot quality data not available — re-run evaluate_weight_agent.py.", styles["warn"]))
        return story

    full    = fq["full_match"]
    partial = fq["partial_match"]

    story.append(Paragraph(
        "The Weight Assignment Agent uses ChromaDB to retrieve the three most "
        "semantically similar few-shot examples for each test JD. Ideally, all three "
        "retrieved examples come from the same domain as the test JD — this is called "
        "a <b>full domain match</b>. In some cases, however, the nearest-neighbour "
        "search retrieves an example from a different domain — this is called a "
        "<b>partial / cross-domain match</b>.",
        styles["body"],
    ))
    story.append(Paragraph(
        "This analysis investigates whether the quality of the retrieved few-shots "
        "affects the agent's accuracy. A higher MAE for the partial-match group would "
        "confirm that cross-domain few-shot retrieval degrades performance — an "
        "important finding for future work on improving the vector store or retrieval "
        "strategy.",
        styles["body"],
    ))

    # Summary comparison table
    story.append(Paragraph("Group Comparison", styles["h2"]))
    sum_rows = [
        ["Group", "n", "Overall MAE", "Description"],
        [
            "Full Domain Match",
            str(full["n"]),
            f"{full['overall_mae']:.4f}" if full["overall_mae"] is not None else "N/A",
            "All 3 few-shots from same domain",
        ],
        [
            "Partial / Cross-Domain",
            str(partial["n"]),
            f"{partial['overall_mae']:.4f}" if partial["overall_mae"] is not None else "N/A",
            "At least 1 few-shot from different domain",
        ],
    ]
    col_widths = [4.0 * cm, 1.5 * cm, 2.8 * cm, 6.5 * cm]
    sum_table = Table(sum_rows, colWidths=col_widths)
    sum_table.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0),  BU_NAVY),
        ("TEXTCOLOR",    (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",     (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 9),
        ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ("GRID",         (0, 0), (-1, -1), 0.4, HexColor("#CBD5E1")),
        ("BACKGROUND",   (0, 1), (-1, 1),  HexColor("#D1FAE5")),  # green tint
        ("BACKGROUND",   (0, 2), (-1, 2),  HexColor("#FEF3C7")),  # orange tint
        ("ALIGN",        (3, 1), (3, -1),  "LEFT"),
    ]))
    story.append(sum_table)
    story.append(Spacer(1, 0.2 * cm))

    # Per-section MAE breakdown
    story.append(Paragraph("Per-Section MAE by Match Group", styles["h2"]))
    sec_rows = [["Section", "Full Match MAE", "Partial Match MAE", "Difference (Partial − Full)"]]
    fm_s = full.get("per_section_mae", {})
    pm_s = partial.get("per_section_mae", {})
    for sec, lbl in zip(SECTIONS, LABELS):
        fm_v = fm_s.get(sec)
        pm_v = pm_s.get(sec)
        if fm_v is not None and pm_v is not None:
            diff = round(pm_v - fm_v, 4)
            diff_str = f"{diff:+.4f}"
        else:
            diff_str = "N/A"
        sec_rows.append([
            lbl,
            f"{fm_v:.4f}" if fm_v is not None else "N/A",
            f"{pm_v:.4f}" if pm_v is not None else "N/A",
            diff_str,
        ])
    col_widths2 = [3.5 * cm, 3.2 * cm, 3.8 * cm, 4.5 * cm]
    sec_table = Table(sec_rows, colWidths=col_widths2)
    sec_table.setStyle(_std_table_style(len(sec_rows) - 1, highlight_last=False))
    story.append(sec_table)
    story.append(Paragraph(
        "Difference = Partial Match MAE − Full Match MAE. Positive values mean "
        "cross-domain few-shots increase error for that section.",
        styles["caption"],
    ))

    story.append(Spacer(1, 0.3 * cm))
    story.append(embed_figure("fig9_fewshot", styles))
    story.append(Paragraph(
        "Figure 9: (a) Overall MAE for full domain-match vs cross-domain groups. "
        "(b) Per-section MAE comparison between the two groups.",
        styles["caption"],
    ))

    if partial["n"] <= 3:
        story.append(Paragraph(
            f"Note: The partial-match group contains only {partial['n']} JD(s). "
            "Results in this group should be interpreted carefully due to the very "
            "small sample size.",
            styles["warn"],
        ))
    return story


def build_key_findings(data: dict, styles: dict) -> list:
    story = section_heading("7. Key Findings", styles)
    metrics  = data["metrics"]
    dm       = data.get("domain_metrics", {})
    sm       = data.get("seniority_metrics", {})
    fq       = data.get("fewshot_quality", {})
    overall  = metrics["overall"]

    r   = overall["pearson_r"]
    mae = overall["mae"]
    if r >= 0.90:
        r_interp = "excellent"
    elif r >= 0.75:
        r_interp = "good"
    else:
        r_interp = "moderate"

    findings = []

    findings.append(
        f"<b>Overall accuracy:</b> The agent achieved an overall MAE of <b>{mae:.4f}</b> "
        f"weight points and a Pearson r of <b>{r:.4f}</b> ({r_interp} ranking consistency) "
        f"across {data['metadata']['successful']} test JDs."
    )

    # Best/worst section
    section_maes = {s: metrics[s]["mae"] for s in SECTIONS}
    best_s  = min(section_maes, key=section_maes.get)
    worst_s = max(section_maes, key=section_maes.get)
    findings.append(
        f"<b>Section accuracy:</b> The agent was most accurate on <b>{best_s.replace('_', ' ')}</b> "
        f"(MAE = {section_maes[best_s]:.4f}) and least accurate on "
        f"<b>{worst_s.replace('_', ' ')}</b> (MAE = {section_maes[worst_s]:.4f}). "
        f"The {worst_s.replace('_', ' ')} section shows a systematic "
        f"{'over' if metrics[worst_s]['me'] > 0 else 'under'}-assignment bias "
        f"(ME = {metrics[worst_s]['me']:+.4f})."
    )

    if dm:
        domain_maes = {d: dm[d]["metrics"]["overall"]["mae"] for d in dm}
        best_d  = DOMAIN_DISPLAY.get(min(domain_maes, key=domain_maes.get), "")
        worst_d = DOMAIN_DISPLAY.get(max(domain_maes, key=domain_maes.get), "")
        findings.append(
            f"<b>Domain performance:</b> The agent performed best on <b>{best_d}</b> JDs "
            f"(MAE = {min(domain_maes.values()):.4f}) and struggled most with "
            f"<b>{worst_d}</b> JDs (MAE = {max(domain_maes.values()):.4f}). "
            "This suggests domain-specific patterns in weight distribution that the "
            "few-shot examples capture with varying effectiveness."
        )

    if sm:
        sen_maes = {s: sm[s]["metrics"]["overall"]["mae"] for s in sm}
        best_sen  = min(sen_maes, key=sen_maes.get)
        worst_sen = max(sen_maes, key=sen_maes.get)
        findings.append(
            f"<b>Seniority performance:</b> {best_sen.capitalize()}-level JDs were handled "
            f"most accurately (MAE = {sen_maes[best_sen]:.4f}), while {worst_sen}-level "
            f"JDs showed the highest error (MAE = {sen_maes[worst_sen]:.4f}). "
            "This reflects the greater variability in weight distributions at certain "
            "seniority levels — for example, entry-level JDs emphasise education more "
            "heavily, which the agent sometimes under-weights."
        )

    if fq and fq["full_match"]["overall_mae"] and fq["partial_match"]["overall_mae"]:
        fm_mae = fq["full_match"]["overall_mae"]
        pm_mae = fq["partial_match"]["overall_mae"]
        delta  = round(pm_mae - fm_mae, 4)
        direction = "higher" if delta > 0 else "lower"
        findings.append(
            f"<b>Few-shot retrieval quality:</b> JDs that received all same-domain "
            f"few-shots achieved an overall MAE of {fm_mae:.4f}, while those with at least "
            f"one cross-domain few-shot had a {direction} MAE of {pm_mae:.4f} "
            f"(difference: {delta:+.4f}). "
            "This demonstrates that the quality of the retrieved few-shot examples "
            "directly impacts accuracy — a key motivation for using domain-aware "
            "vector retrieval in future iterations."
        )

    findings.append(
        "<b>Failure rate:</b> "
        f"{data['metadata']['failed']} out of {data['metadata']['test_set_size']} JDs "
        "failed after 5 inference attempts (Pydantic validation: weights did not sum "
        "to 10.0). This indicates a small but non-zero rate of LLM output constraint "
        "violation that could be addressed with stricter sampling or post-processing."
    )

    for item in findings:
        story.append(Paragraph(f"\u2022  {item}", styles["bullet"]))
        story.append(Spacer(1, 0.1 * cm))

    return story


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Generate PDF evaluation report")
    parser.add_argument("--file", type=Path, default=None,
                        help="Path to a specific results JSON (default: latest)")
    args = parser.parse_args()

    data   = load_latest(args.file)
    styles = build_styles()

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    for key in ("domain_metrics", "seniority_metrics", "fewshot_quality"):
        if key not in data:
            print(f"WARNING: '{key}' missing — run evaluate_weight_agent.py first.")
            print("         Report will be generated with available data only.")
            break

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=2.5 * cm,
        rightMargin=2.5 * cm,
        topMargin=2.5 * cm,
        bottomMargin=2.5 * cm,
        title="Weight Assignment Agent — Evaluation Report",
        author="Hassam Kafeel",
    )

    story = []
    story += build_title_page(data, styles)
    story.append(PageBreak())
    story += build_evaluation_setup(data, styles)
    story += build_metric_definitions(styles)
    story.append(PageBreak())
    story += build_overall_results(data, styles)
    story.append(PageBreak())
    story += build_domain_results(data, styles)
    story.append(PageBreak())
    story += build_seniority_results(data, styles)
    story.append(PageBreak())
    story += build_fewshot_analysis(data, styles)
    story += build_key_findings(data, styles)

    doc.build(story)
    print(f"\n  Report saved: {OUT_PDF}")
    print("Done.")


if __name__ == "__main__":
    main()
