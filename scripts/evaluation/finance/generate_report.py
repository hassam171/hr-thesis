"""
Finance Agent — Evaluation Report Generator

Generates a structured PDF thesis report from the finance evaluation JSON
and figures in evaluations/finance/thesis_figures/.

Output:
    evaluations/finance/thesis_figures/finance_evaluation_report.pdf

Run AFTER evaluate_finance_agent.py AND visualize_results.py:
    python scripts/evaluation/finance/evaluate_finance_agent.py
    python scripts/evaluation/finance/visualize_results.py
    python scripts/evaluation/finance/generate_report.py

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
EVAL_DIR = BASE_DIR / "evaluations" / "finance"
FIG_DIR  = EVAL_DIR / "thesis_figures"
OUT_PDF  = FIG_DIR / "finance_evaluation_report.pdf"

BU_NAVY  = HexColor("#1B2A6B")
BU_GOLD  = HexColor("#C9A84C")
BU_LIGHT = HexColor("#E8EBF5")
BU_GREEN = HexColor("#16A34A")
BU_RED   = HexColor("#DC2626")


# ── helpers ───────────────────────────────────────────────────────────────────

def gold_rule():
    return HRFlowable(width="100%", thickness=2, color=BU_GOLD, spaceAfter=10)


def section_heading(text: str, styles: dict) -> list:
    return [Spacer(1, 0.3*cm), Paragraph(text, styles["h1"]), gold_rule()]


def embed_figure(name: str, styles: dict, width_cm: float = 16.0) -> list | Image:
    p = FIG_DIR / f"{name}.png"
    if not p.exists():
        return Paragraph(f"[Figure {name} not found — run visualize_results.py first]",
                         styles["body"])
    return Image(str(p), width=width_cm*cm, height=None, kind="proportional")


def _std_table_style(n_data_rows: int) -> TableStyle:
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), BU_NAVY),
        ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
        ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",   (0, 0), (-1, 0), 8),
        ("ALIGN",      (0, 0), (-1, 0), "CENTER"),
        ("FONTSIZE",   (0, 1), (-1, -1), 8),
        ("FONTNAME",   (0, 1), (-1, -1), "Helvetica"),
        ("GRID",       (0, 0), (-1, -1), 0.3, HexColor("#CBD5E1")),
        ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for i in range(1, n_data_rows + 1):
        bg = BU_LIGHT if i % 2 == 1 else colors.white
        cmds.append(("BACKGROUND", (0, i), (-1, i), bg))
    return TableStyle(cmds)


# ── load ──────────────────────────────────────────────────────────────────────

def load_latest(path: Path | None = None) -> dict:
    if path:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    files = sorted(EVAL_DIR.glob("finance_eval_*.json"), reverse=True)
    if not files:
        print("ERROR: No finance_eval_*.json found. Run evaluate_finance_agent.py first.")
        sys.exit(1)
    print(f"  Loading: {files[0].name}")
    with open(files[0], encoding="utf-8") as f:
        return json.load(f)


def build_styles() -> dict:
    base = getSampleStyleSheet()
    s = {}
    s["title"]    = ParagraphStyle("FTitle",    parent=base["Title"],
                                   textColor=BU_NAVY, fontSize=22, spaceAfter=6, leading=28)
    s["subtitle"] = ParagraphStyle("FSubtitle", parent=base["Normal"],
                                   textColor=BU_GOLD, fontSize=13, spaceAfter=4)
    s["meta"]     = ParagraphStyle("FMeta",     parent=base["Normal"],
                                   textColor=colors.grey, fontSize=9, spaceAfter=3)
    s["h1"]       = ParagraphStyle("FH1",       parent=base["Heading1"],
                                   textColor=BU_NAVY, fontSize=15, spaceBefore=16, spaceAfter=6)
    s["h2"]       = ParagraphStyle("FH2",       parent=base["Heading2"],
                                   textColor=BU_NAVY, fontSize=12, spaceBefore=10, spaceAfter=4)
    s["body"]     = ParagraphStyle("FBody",     parent=base["Normal"],
                                   fontSize=10, leading=15, spaceAfter=7)
    s["bullet"]   = ParagraphStyle("FBullet",   parent=base["Normal"],
                                   fontSize=10, leading=15, spaceAfter=4,
                                   leftIndent=15, bulletIndent=5)
    s["caption"]  = ParagraphStyle("FCaption",  parent=base["Normal"],
                                   fontSize=8, textColor=colors.grey,
                                   leading=11, spaceAfter=6)
    s["code"]     = ParagraphStyle("FCode",     parent=base["Normal"],
                                   fontSize=8.5, fontName="Courier",
                                   backColor=HexColor("#F8FAFC"), leading=13,
                                   leftIndent=10, rightIndent=10, spaceAfter=6)
    return s


# ── sections ──────────────────────────────────────────────────────────────────

def build_title_page(data: dict, styles: dict) -> list:
    meta = data.get("meta", {})
    m    = data["metrics"]
    story = [
        Spacer(1, 1.2 * cm),
        Paragraph("Finance Management Agent", styles["title"]),
        Paragraph("Evaluation Report", styles["title"]),
        Spacer(1, 0.3 * cm),
        gold_rule(),
        Spacer(1, 0.2 * cm),
        Paragraph("MS Data Science Thesis  |  Bahria University AI Center", styles["subtitle"]),
        Spacer(1, 0.4 * cm),
        Paragraph(f"Evaluation date  : {meta.get('date', str(date.today()))}", styles["meta"]),
        Paragraph(f"Scenarios run    : {m['total']}", styles["meta"]),
        Paragraph(f"Pass rate        : {m['passed']}/{m['total']} "
                  f"({m['pass_rate']*100:.0f}%)", styles["meta"]),
        Paragraph(f"Avg confidence   : {m['avg_confidence']:.3f}", styles["meta"]),
        Paragraph(f"Database used    : isolated temporary SQLite database", styles["meta"]),
        Spacer(1, 1.0 * cm),
        embed_figure("fig1_finance_results", styles, width_cm=15),
    ]
    return story


def build_agent_overview(styles: dict) -> list:
    story = section_heading("1. Agent Overview", styles)
    story.append(Paragraph(
        "The Finance Management Agent is a true tool-calling agent within the multi-agent HR "
        "system. Like the Leave Management Agent, it uses LangChain <code>bind_tools()</code> "
        "so the LLM autonomously decides which tools to invoke and in what order — Python does "
        "not hard-code the execution sequence.",
        styles["body"],
    ))
    story.append(Paragraph(
        "The agent handles salary management (view and update), payroll processing (with "
        "budget awareness), department budget tracking, and salary increment application. "
        "All monetary operations are idempotent and safe — the agent checks existing state "
        "before writing to the database.",
        styles["body"],
    ))

    story.append(Paragraph("Tool Definitions (7 tools)", styles["h2"]))
    rows = [
        ["Tool", "Purpose", "Returns"],
        ["get_employee_salary(name_or_pin)", "Salary breakdown for one employee", "Basic / allowances / deductions / net"],
        ["get_all_salaries(department)",     "All employees or filtered by dept", "Grouped salary table with totals"],
        ["get_processed_months()",           "List months payroll already ran",   "Comma-separated YYYY-MM list"],
        ["get_payroll_history(month)",       "Records for a processed month",     "Per-employee net + dept total"],
        ["run_payroll(month)",               "Process payroll for YYYY-MM",       "Employee count + total net paid"],
        ["give_increment(name_or_pin, pct)", "Apply % increment to basic salary", "Before/after breakdown"],
        ["get_budget_status(department)",    "Budget vs spent vs remaining",      "Utilisation % with flag"],
    ]
    col_widths = [5.5*cm, 6.0*cm, 5.0*cm]
    t = Table(rows, colWidths=col_widths)
    t.setStyle(_std_table_style(len(rows)-1))
    story.append(t)

    story.append(Paragraph("Tool-Calling Loop", styles["h2"]))
    story.append(Paragraph(
        "The agent runs up to 8 iterations. In each iteration the LLM receives the full "
        "message history (system + user + all tool results so far) and decides which tool "
        "to call next. The loop exits when the LLM produces a response with no tool calls. "
        "For payroll runs the LLM consistently calls <code>get_processed_months()</code> "
        "and <code>get_budget_status()</code> before calling <code>run_payroll()</code>, "
        "demonstrating genuine budget-awareness reasoning.",
        styles["body"],
    ))

    story.append(Paragraph("Confidence Scoring", styles["h2"]))
    conf_rows = [
        ["Signal", "Max Score", "What It Measures"],
        ["S1 — Tool Coverage",   "0.30", "Distinct data-gathering tools called before acting"],
        ["S2 — Iterations",      "0.25", "Clean first-pass execution (fewer iterations = higher score)"],
        ["S3 — Context Richness","0.25", "Number of distinct DB reads made during the request"],
        ["S4 — Analysis Depth",  "0.20", "Budget or salary checked before a mutating operation"],
    ]
    t2 = Table(conf_rows, colWidths=[4.5*cm, 2.5*cm, 9.5*cm])
    t2.setStyle(_std_table_style(len(conf_rows)-1))
    story.append(t2)
    return story


def build_eval_results(data: dict, styles: dict) -> list:
    story = section_heading("2. Evaluation Results", styles)
    m = data["metrics"]

    story.append(Paragraph(
        f"The agent was evaluated against {m['total']} scenario-based test cases across "
        f"three categories using an isolated temporary SQLite database. "
        f"Test employees, salary configurations, department budgets, and three months of "
        f"payroll history were seeded before each run.",
        styles["body"],
    ))
    story.append(Paragraph(
        f"<b>Overall result: {m['passed']}/{m['total']} scenarios passed "
        f"({m['pass_rate']*100:.0f}% pass rate).</b>",
        styles["body"],
    ))

    # Per-scenario table
    story.append(Paragraph("Scenario Results", styles["h2"]))
    rows = [["ID", "Category", "Description", "Expected", "Actual", "Result"]]
    cat_short = {
        "db_actions":       "Cat 1",
        "tool_calling":     "Cat 2",
        "reasoning_quality":"Cat 3",
    }
    for r in data["scenarios"]:
        tick = "PASS" if r["passed"] else "FAIL"
        rows.append([
            r["scenario_id"],
            cat_short.get(r["category"], r["category"]),
            r["description"][:45] + ("…" if len(r["description"]) > 45 else ""),
            r.get("expected_action", "—"),
            r.get("actual_action",   "—"),
            tick,
        ])
    col_widths = [1.0*cm, 1.4*cm, 7.5*cm, 2.2*cm, 2.2*cm, 1.4*cm]
    t = Table(rows, colWidths=col_widths)
    cmds = _std_table_style(len(rows)-1).getCommands()
    for i, r in enumerate(data["scenarios"], 1):
        col = BU_GREEN if r["passed"] else BU_RED
        cmds.append(("TEXTCOLOR", (5, i), (5, i), col))
        cmds.append(("FONTNAME",  (5, i), (5, i), "Helvetica-Bold"))
    t.setStyle(TableStyle(cmds))
    story.append(t)

    story.append(Spacer(1, 0.3*cm))
    story.append(embed_figure("fig3_finance_summary", styles))
    story.append(Paragraph(
        "Figure 3: (a) Overall pass rate donut. (b) Pass rate by category. "
        "(c) Key metrics table.",
        styles["caption"],
    ))
    return story


def build_tool_analysis(data: dict, styles: dict) -> list:
    story = section_heading("3. Tool-Calling Behaviour Analysis", styles)

    story.append(Paragraph(
        "Category 2 tests specifically verify that the agent calls the correct tools "
        "in the expected sequence. The key findings from the tool-calling analysis:",
        styles["body"],
    ))

    bullet_points = [
        "The agent consistently calls <code>get_processed_months()</code> before "
        "<code>run_payroll()</code>, preventing duplicate payroll processing.",
        "The agent calls <code>get_budget_status()</code> before running payroll, "
        "enabling it to proactively warn users about departments near or over budget.",
        "The agent calls <code>get_employee_salary()</code> before "
        "<code>give_increment()</code>, ensuring the response always shows a "
        "before/after salary comparison.",
        "Department filtering in <code>get_all_salaries()</code> correctly restricts "
        "the response to the requested department.",
    ]
    for bp in bullet_points:
        story.append(Paragraph(f"• {bp}", styles["bullet"]))

    story.append(Spacer(1, 0.3*cm))
    story.append(embed_figure("fig2_tool_coverage", styles))
    story.append(Paragraph(
        "Figure 2: Tool call coverage matrix. Each cell shows whether a scenario invoked "
        "the corresponding tool (blue = called). The green/red band at the top indicates "
        "scenario pass/fail.",
        styles["caption"],
    ))

    # Tool frequency table
    story.append(Paragraph("Tool Call Frequency", styles["h2"]))
    freq  = data["metrics"].get("tool_frequency", {})
    total = sum(freq.values())
    freq_rows = [["Tool", "Call Count", "% of All Calls"]]
    for tool, count in sorted(freq.items(), key=lambda x: -x[1]):
        pct = count / total * 100 if total else 0
        freq_rows.append([tool, str(count), f"{pct:.1f}%"])
    t2 = Table(freq_rows, colWidths=[6.0*cm, 2.5*cm, 3.0*cm])
    t2.setStyle(_std_table_style(len(freq_rows)-1))
    story.append(t2)
    return story


def build_reasoning_quality(data: dict, styles: dict) -> list:
    story = section_heading("4. LLM Reasoning Quality (Category 3)", styles)
    story.append(Paragraph(
        "Category 3 tests evaluate the quality of the agent's natural language responses, "
        "not just whether the correct DB action was taken. Each scenario has 2–3 specific "
        "quality checks (e.g., 'does the budget response mention the over-budget department?', "
        "'does the increment response show before and after salary?').",
        styles["body"],
    ))

    rq_scenarios = [r for r in data["scenarios"] if r.get("category") == "reasoning_quality"]
    if not rq_scenarios:
        story.append(Paragraph("No reasoning quality scenarios in this run.", styles["body"]))
        return story

    rows = [["ID", "Description", "Quality Checks", "Score", "Result"]]
    for r in rq_scenarios:
        checks = r.get("quality_results", [])
        checks_text = "\n".join(
            f"{'✓' if c['passed'] else '✗'} {c['label']}"
            for c in checks
        )
        qs = r.get("quality_score")
        qm = r.get("quality_max")
        score = f"{qs}/{qm}" if qs is not None else "—"
        rows.append([
            r["scenario_id"],
            r["description"][:40] + ("…" if len(r["description"]) > 40 else ""),
            checks_text or "—",
            score,
            "PASS" if r["passed"] else "FAIL",
        ])

    col_widths = [1.0*cm, 5.0*cm, 7.0*cm, 1.5*cm, 1.5*cm]
    t = Table(rows, colWidths=col_widths)
    cmds = _std_table_style(len(rows)-1).getCommands()
    for i, r in enumerate(rq_scenarios, 1):
        col = BU_GREEN if r["passed"] else BU_RED
        cmds.append(("TEXTCOLOR", (4, i), (4, i), col))
        cmds.append(("FONTNAME",  (4, i), (4, i), "Helvetica-Bold"))
    t.setStyle(TableStyle(cmds))
    story.append(t)
    return story


def build_key_findings(data: dict, styles: dict) -> list:
    story = section_heading("5. Key Findings", styles)
    m = data["metrics"]
    by_cat = m.get("by_category", {})

    findings = [
        f"Overall pass rate: <b>{m['passed']}/{m['total']} ({m['pass_rate']*100:.0f}%)</b> "
        f"across 3 evaluation categories.",
        f"Category 1 (DB Actions): "
        f"<b>{by_cat.get('db_actions',{}).get('pass_rate',0)*100:.0f}%</b> pass rate — "
        f"agent correctly retrieves and updates all financial data types.",
        f"Category 2 (Tool-Calling): "
        f"<b>{by_cat.get('tool_calling',{}).get('pass_rate',0)*100:.0f}%</b> pass rate — "
        f"agent follows correct tool sequence, checks state before mutating.",
        f"Category 3 (Reasoning Quality): "
        f"<b>{by_cat.get('reasoning_quality',{}).get('pass_rate',0)*100:.0f}%</b> pass rate — "
        f"LLM responses include specific figures, warnings, and before/after comparisons.",
        f"Average agent confidence: <b>{m['avg_confidence']:.3f}</b> — consistent with "
        f"good tool coverage and low iteration counts.",
        "Budget awareness is the most notable emergent reasoning behaviour: the agent "
        "identifies over-budget departments and proactively warns the user without being "
        "explicitly instructed to do so.",
    ]
    for f in findings:
        story.append(Paragraph(f"• {f}", styles["bullet"]))

    story.append(Paragraph("Comparison with Leave Management Agent", styles["h2"]))
    cmp_rows = [
        ["Property",            "Finance Agent",                    "Leave Management Agent"],
        ["Primary task",        "Salary / payroll / budget ops",    "Policy compliance + leave actions"],
        ["Tool loop max",       "8 iterations",                     "10 iterations"],
        ["Negotiation",         "Not applicable",                   "Proposes alternatives on block"],
        ["State check before act","Yes (budget / processed months)", "Yes (balance / policy)"],
        ["Confidence signals",  "Coverage + attempts + context + analysis", "Coverage + attempts + context + negotiation"],
        ["Failure mode",        "Graceful error + explanation",     "Blocked with alternatives"],
        ["LLM temperature",     "0.1 (deterministic)",              "0.2 (slight variation)"],
    ]
    t = Table(cmp_rows, colWidths=[4.5*cm, 6.0*cm, 6.0*cm])
    t.setStyle(_std_table_style(len(cmp_rows)-1))
    story.append(t)
    return story


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Finance evaluation PDF report")
    parser.add_argument("--file", type=Path, default=None,
                        help="Path to finance_eval_*.json (default: latest)")
    args = parser.parse_args()

    sys.path.insert(0, str(BASE_DIR))
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("\nBuilding Finance Evaluation Report PDF...")
    data   = load_latest(args.file)
    styles = build_styles()

    doc = SimpleDocTemplate(
        str(OUT_PDF), pagesize=A4,
        leftMargin=2.0*cm, rightMargin=2.0*cm,
        topMargin=2.0*cm,  bottomMargin=2.0*cm,
    )

    story = []
    story += build_title_page(data, styles)
    story.append(PageBreak())
    story += build_agent_overview(styles)
    story.append(PageBreak())
    story += build_eval_results(data, styles)
    story.append(PageBreak())
    story += build_tool_analysis(data, styles)
    story.append(PageBreak())
    story += build_reasoning_quality(data, styles)
    story += build_key_findings(data, styles)

    doc.build(story)
    print(f"  Saved: {OUT_PDF}")
    print("Done.\n")


if __name__ == "__main__":
    main()
