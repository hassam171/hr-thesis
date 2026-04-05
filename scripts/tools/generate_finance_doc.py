"""
Generate Finance Overview document — PDF + DOCX.

Includes:
  - Full employee salary table (all 25 employees)
  - Department budget allocation vs spent vs remaining
  - Payroll history summary (Jan–Apr 2026)

Saves to docs/finance_overview.pdf and docs/finance_overview.docx

Run:
    python scripts/tools/generate_finance_doc.py

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.db.database import db

DOCS_DIR = Path(__file__).resolve().parents[2] / "docs"
DOCS_DIR.mkdir(exist_ok=True)
TODAY = date.today()


# ── fetch data ─────────────────────────────────────────────────────────────────

def get_salary_data():
    records = db.get_all_salary_configs()
    return sorted(records, key=lambda r: (r["department"], r["full_name"]))


def get_budget_data():
    return db.get_budget_status()


def get_payroll_history():
    with db._conn() as con:
        months = [r[0] for r in con.execute(
            "SELECT DISTINCT month FROM payroll_records ORDER BY month"
        ).fetchall()]
    summaries = {}
    for m in months:
        rows = db.get_payroll_summary(m)
        summaries[m] = {
            "employees": len(rows),
            "total_net": sum(r["net_salary"] for r in rows),
        }
    return summaries


# ── PDF ────────────────────────────────────────────────────────────────────────

def generate_pdf(salaries, budgets, payroll):
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Table, TableStyle,
        Paragraph, Spacer, HRFlowable, PageBreak,
    )

    pdf_path = DOCS_DIR / "finance_overview.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=landscape(A4),
                            leftMargin=1.5*cm, rightMargin=1.5*cm,
                            topMargin=2*cm, bottomMargin=2*cm)

    navy  = colors.HexColor("#1B2A6B")
    gold  = colors.HexColor("#C9A84C")
    light = colors.HexColor("#EEF2FF")
    green = colors.HexColor("#DCFCE7")
    red   = colors.HexColor("#FEE2E2")

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], textColor=navy,
                         fontSize=16, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=navy,
                         fontSize=12, spaceBefore=12, spaceAfter=4)
    meta = ParagraphStyle("meta", parent=styles["Normal"], textColor=colors.grey,
                           fontSize=9, spaceAfter=10)
    note = ParagraphStyle("note", parent=styles["Normal"], textColor=colors.HexColor("#DC2626"),
                           fontSize=8.5, spaceAfter=8)

    def std_style(n_data_rows):
        cmds = [
            ("BACKGROUND",  (0, 0), (-1, 0), navy),
            ("TEXTCOLOR",   (0, 0), (-1, 0), colors.white),
            ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",    (0, 0), (-1, 0), 8),
            ("ALIGN",       (0, 0), (-1, 0), "CENTER"),
            ("FONTSIZE",    (0, 1), (-1, -1), 8),
            ("FONTNAME",    (0, 1), (-1, -1), "Helvetica"),
            ("GRID",        (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING",  (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
        for i in range(1, n_data_rows + 1):
            bg = light if i % 2 == 1 else colors.white
            cmds.append(("BACKGROUND", (0, i), (-1, i), bg))
        return TableStyle(cmds)

    story = [
        Paragraph("Bahria University AI Center", h1),
        Paragraph("Finance Overview — Salary, Budget & Payroll", h1),
        HRFlowable(width="100%", thickness=2, color=gold),
        Spacer(1, 0.2*cm),
        Paragraph(f"Generated: {TODAY.strftime('%d %B %Y')}  |  Fiscal Year: 2026  |  "
                  f"Employees: {len(salaries)}", meta),
        Paragraph("CONFIDENTIAL — Finance / DBA Use Only", note),
    ]

    # ── Salary Table ──────────────────────────────────────────────────────────
    story.append(Paragraph("1. Employee Salary Overview", h2))
    headers = ["#", "Name", "Department", "Designation", "Status",
               "Basic (Rs)", "Allowances (Rs)", "Deductions (Rs)", "Net (Rs)"]
    rows = [headers]
    for i, s in enumerate(salaries, 1):
        net = s["basic_salary"] + s["allowances"] - s["deductions"]
        rows.append([
            str(i),
            s["full_name"],
            s["department"],
            s["designation"][:30],
            s.get("employment_status", "Permanent"),
            f"{s['basic_salary']:,.0f}",
            f"{s['allowances']:,.0f}",
            f"{s['deductions']:,.0f}",
            f"{net:,.0f}",
        ])
    # total row
    total_net = sum(s["basic_salary"]+s["allowances"]-s["deductions"] for s in salaries)
    rows.append(["", "TOTAL", "", "", "",
                 f"{sum(s['basic_salary'] for s in salaries):,.0f}",
                 f"{sum(s['allowances'] for s in salaries):,.0f}",
                 f"{sum(s['deductions'] for s in salaries):,.0f}",
                 f"{total_net:,.0f}"])

    col_widths = [0.8*cm, 3.5*cm, 2.6*cm, 4.5*cm, 2.6*cm, 2.5*cm, 2.8*cm, 2.8*cm, 2.5*cm]
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    cmds = std_style(len(rows)-2).getCommands()
    # total row bold
    cmds += [
        ("BACKGROUND", (0, -1), (-1, -1), navy),
        ("TEXTCOLOR",  (0, -1), (-1, -1), colors.white),
        ("FONTNAME",   (0, -1), (-1, -1), "Helvetica-Bold"),
    ]
    t.setStyle(TableStyle(cmds))
    story.append(t)

    # ── Budget Table ──────────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("2. Department Budget Status — FY 2026", h2))
    b_headers = ["Department", "Allocated (Rs)", "Spent — Payroll (Rs)",
                 "Remaining (Rs)", "% Used", "Status"]
    b_rows = [b_headers]
    for b in budgets:
        pct = b["pct_used"]
        status = "OVER BUDGET" if pct > 100 else ("HIGH" if pct >= 80 else "OK")
        b_rows.append([
            b["department"],
            f"{b['allocated']:,.0f}",
            f"{b['spent']:,.0f}",
            f"{b['remaining']:,.0f}",
            f"{pct:.1f}%",
            status,
        ])
    total_alloc   = sum(b["allocated"]  for b in budgets)
    total_spent   = sum(b["spent"]       for b in budgets)
    total_remain  = sum(b["remaining"]   for b in budgets)
    b_rows.append(["TOTAL",
                   f"{total_alloc:,.0f}", f"{total_spent:,.0f}",
                   f"{total_remain:,.0f}", "—", ""])

    b_col = [3*cm, 3.5*cm, 4*cm, 3.5*cm, 2*cm, 2.5*cm]
    bt = Table(b_rows, colWidths=b_col, repeatRows=1)
    b_cmds = std_style(len(b_rows)-2).getCommands()
    # colour status column
    for i, b in enumerate(budgets, 1):
        pct = b["pct_used"]
        bg  = red if pct > 100 else (colors.HexColor("#FEF9C3") if pct >= 80 else green)
        b_cmds.append(("BACKGROUND", (5, i), (5, i), bg))
        b_cmds.append(("FONTNAME",   (5, i), (5, i), "Helvetica-Bold"))
    b_cmds += [
        ("BACKGROUND", (0, -1), (-1, -1), navy),
        ("TEXTCOLOR",  (0, -1), (-1, -1), colors.white),
        ("FONTNAME",   (0, -1), (-1, -1), "Helvetica-Bold"),
    ]
    bt.setStyle(TableStyle(b_cmds))
    story.append(bt)

    # ── Payroll History ────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.6*cm))
    story.append(Paragraph("3. Payroll History Summary", h2))
    p_headers = ["Month", "Employees Paid", "Total Net (Rs)", "Avg Net / Employee (Rs)"]
    p_rows    = [p_headers]
    for month in sorted(payroll.keys()):
        rec   = payroll[month]
        avg   = rec["total_net"] / rec["employees"] if rec["employees"] else 0
        p_rows.append([
            month,
            str(rec["employees"]),
            f"{rec['total_net']:,.0f}",
            f"{avg:,.0f}",
        ])
    p_col = [3*cm, 3.5*cm, 4*cm, 4.5*cm]
    pt = Table(p_rows, colWidths=p_col, repeatRows=1)
    pt.setStyle(std_style(len(p_rows)-1))
    story.append(pt)

    doc.build(story)
    print(f"PDF saved: {pdf_path}")
    return pdf_path


# ── DOCX ───────────────────────────────────────────────────────────────────────

def generate_docx(salaries, budgets, payroll):
    from docx import Document
    from docx.shared import Pt, RGBColor, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    def set_cell_bg(cell, hex_color):
        tc   = cell._tc
        tcPr = tc.get_or_add_tcPr()
        shd  = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), hex_color)
        tcPr.append(shd)

    def add_row(table, vals, bold=False, bg=None):
        row = table.add_row()
        for i, v in enumerate(vals):
            cell = row.cells[i]
            cell.text = str(v)
            run  = cell.paragraphs[0].runs[0]
            run.font.size = Pt(8.5)
            run.font.bold = bold
            if bg:
                set_cell_bg(cell, bg)
        return row

    doc = Document()
    for section in doc.sections:
        section.left_margin = section.right_margin = Cm(1.5)
        section.top_margin  = section.bottom_margin = Cm(2)

    h = doc.add_heading("Bahria University AI Center — Finance Overview", level=1)
    h.runs[0].font.color.rgb = RGBColor(0x1B, 0x2A, 0x6B)
    sub = doc.add_paragraph(f"Generated: {TODAY.strftime('%d %B %Y')}  |  CONFIDENTIAL")
    sub.runs[0].font.color.rgb = RGBColor(0xDC, 0x26, 0x26)
    sub.runs[0].font.size = Pt(9)
    doc.add_paragraph()

    # Salary table
    h2 = doc.add_heading("1. Employee Salary Overview", level=2)
    h2.runs[0].font.color.rgb = RGBColor(0x1B, 0x2A, 0x6B)

    cols = ["#", "Name", "Department", "Designation", "Status",
            "Basic (Rs)", "Allowances (Rs)", "Deductions (Rs)", "Net (Rs)"]
    t = doc.add_table(rows=1, cols=len(cols))
    t.style = "Table Grid"
    hdr_row = t.rows[0]
    for i, c in enumerate(cols):
        cell = hdr_row.cells[i]
        cell.text = c
        run  = cell.paragraphs[0].runs[0]
        run.font.bold = True
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(255, 255, 255)
        set_cell_bg(cell, "1B2A6B")

    for idx, s in enumerate(salaries, 1):
        net = s["basic_salary"] + s["allowances"] - s["deductions"]
        bg  = "EEF2FF" if idx % 2 == 1 else "FFFFFF"
        add_row(t, [idx, s["full_name"], s["department"], s["designation"][:30],
                    s.get("employment_status", "Permanent"),
                    f"{s['basic_salary']:,.0f}", f"{s['allowances']:,.0f}",
                    f"{s['deductions']:,.0f}", f"{net:,.0f}"], bg=bg)

    total_net = sum(s["basic_salary"]+s["allowances"]-s["deductions"] for s in salaries)
    add_row(t, ["", "TOTAL", "", "", "",
                f"{sum(s['basic_salary'] for s in salaries):,.0f}",
                f"{sum(s['allowances'] for s in salaries):,.0f}",
                f"{sum(s['deductions'] for s in salaries):,.0f}",
                f"{total_net:,.0f}"], bold=True, bg="1B2A6B")

    doc.add_paragraph()

    # Budget table
    h2b = doc.add_heading("2. Department Budget Status — FY 2026", level=2)
    h2b.runs[0].font.color.rgb = RGBColor(0x1B, 0x2A, 0x6B)
    bt = doc.add_table(rows=1, cols=6)
    bt.style = "Table Grid"
    for i, c in enumerate(["Department", "Allocated", "Spent", "Remaining", "% Used", "Status"]):
        cell = bt.rows[0].cells[i]
        cell.text = c
        run = cell.paragraphs[0].runs[0]
        run.font.bold = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(255, 255, 255)
        set_cell_bg(cell, "1B2A6B")

    for b in budgets:
        pct = b["pct_used"]
        status = "OVER BUDGET" if pct > 100 else ("HIGH" if pct >= 80 else "OK")
        stat_bg = "FEE2E2" if pct > 100 else ("FEF9C3" if pct >= 80 else "DCFCE7")
        row = bt.add_row()
        vals = [b["department"], f"{b['allocated']:,.0f}", f"{b['spent']:,.0f}",
                f"{b['remaining']:,.0f}", f"{pct:.1f}%", status]
        for i, v in enumerate(vals):
            cell = row.cells[i]
            cell.text = str(v)
            run = cell.paragraphs[0].runs[0]
            run.font.size = Pt(8.5)
            if i == 5:
                run.font.bold = True
                set_cell_bg(cell, stat_bg)

    doc.add_paragraph()

    # Payroll history
    h2p = doc.add_heading("3. Payroll History Summary", level=2)
    h2p.runs[0].font.color.rgb = RGBColor(0x1B, 0x2A, 0x6B)
    pt = doc.add_table(rows=1, cols=4)
    pt.style = "Table Grid"
    for i, c in enumerate(["Month", "Employees", "Total Net (Rs)", "Avg (Rs)"]):
        cell = pt.rows[0].cells[i]
        cell.text = c
        run = cell.paragraphs[0].runs[0]
        run.font.bold = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(255, 255, 255)
        set_cell_bg(cell, "1B2A6B")

    for month in sorted(payroll.keys()):
        rec = payroll[month]
        avg = rec["total_net"] / rec["employees"] if rec["employees"] else 0
        row = pt.add_row()
        for i, v in enumerate([month, str(rec["employees"]),
                                f"{rec['total_net']:,.0f}", f"{avg:,.0f}"]):
            cell = row.cells[i]
            cell.text = v
            cell.paragraphs[0].runs[0].font.size = Pt(8.5)

    doc.add_paragraph()
    note = doc.add_paragraph("CONFIDENTIAL — Finance / DBA Use Only. Do not distribute.")
    note.runs[0].font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    note.runs[0].font.size = Pt(8)

    docx_path = DOCS_DIR / "finance_overview.docx"
    doc.save(str(docx_path))
    print(f"DOCX saved: {docx_path}")
    return docx_path


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Fetching finance data from database...")
    salaries = get_salary_data()
    budgets  = get_budget_data()
    payroll  = get_payroll_history()
    print(f"  Employees:     {len(salaries)}")
    print(f"  Departments:   {len(budgets)}")
    print(f"  Payroll months:{len(payroll)}")

    generate_pdf(salaries, budgets, payroll)
    generate_docx(salaries, budgets, payroll)
    print("\nDone — docs/finance_overview.pdf + .docx")
