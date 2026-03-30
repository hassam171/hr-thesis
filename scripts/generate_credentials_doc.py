"""
Generate employee credentials document — PDF + DOCX.

Saves to docs/employee_credentials.pdf and docs/employee_credentials.docx

Run:
    python scripts/generate_credentials_doc.py

Author: Hassam Kafeel
"""
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.db.database import db

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
DOCS_DIR.mkdir(exist_ok=True)

# ── fetch data ────────────────────────────────────────────────────────────────

def get_employee_data():
    users = db.get_all_users()
    credentials = db.get_all_credentials()
    result = []
    for u in sorted(users, key=lambda x: x["pin"]):
        result.append({
            "id":          u["id"],
            "name":        u["full_name"],
            "pin":         u["pin"],
            "password":    credentials.get(u["id"], "N/A"),
            "role":        u["role"],
            "designation": u["designation"],
            "department":  u["department"],
            "status":      "Active" if u["is_active"] else "Inactive",
        })
    return result


# ── PDF ───────────────────────────────────────────────────────────────────────

def generate_pdf(employees):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (SimpleDocTemplate, Table, TableStyle,
                                    Paragraph, Spacer)

    pdf_path = DOCS_DIR / "employee_credentials.pdf"
    doc      = SimpleDocTemplate(str(pdf_path), pagesize=A4,
                                  leftMargin=2*cm, rightMargin=2*cm,
                                  topMargin=2*cm, bottomMargin=2*cm)

    styles   = getSampleStyleSheet()
    navy     = colors.HexColor("#1B2A6B")
    gold     = colors.HexColor("#C9A84C")

    title_style = ParagraphStyle("title", parent=styles["Heading1"],
                                  textColor=navy, fontSize=18, spaceAfter=4)
    sub_style   = ParagraphStyle("sub", parent=styles["Normal"],
                                  textColor=colors.grey, fontSize=10, spaceAfter=2)
    warn_style  = ParagraphStyle("warn", parent=styles["Normal"],
                                  textColor=colors.HexColor("#DC2626"),
                                  fontSize=9, spaceAfter=12)

    elements = [
        Paragraph("Bahria University AI Center", title_style),
        Paragraph("HR Management System — Employee Credentials", sub_style),
        Paragraph(f"Generated: {date.today().strftime('%d %B %Y')} | CONFIDENTIAL — DBA Use Only", warn_style),
    ]

    # table data
    headers = ["#", "Full Name", "PIN", "Password", "Role", "Designation", "Dept", "Status"]
    rows    = [headers]
    for e in employees:
        rows.append([
            str(e["id"]),
            e["name"],
            e["pin"],
            e["password"],
            e["role"],
            e["designation"],
            e["department"],
            e["status"],
        ])

    col_widths = [1*cm, 4*cm, 3.5*cm, 2.8*cm, 2*cm, 4*cm, 2.5*cm, 1.8*cm]

    table = Table(rows, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        # header
        ("BACKGROUND",    (0, 0), (-1, 0), navy),
        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0), 8),
        ("ALIGN",         (0, 0), (-1, 0), "CENTER"),
        # body
        ("FONTSIZE",      (0, 1), (-1, -1), 7.5),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF2FF")]),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        # password column — highlight
        ("BACKGROUND",    (3, 1), (3, -1), colors.HexColor("#FEF3C7")),
        ("FONTNAME",      (3, 1), (3, -1), "Courier"),
    ]))

    elements.append(table)
    elements.append(Spacer(1, 0.5*cm))
    elements.append(Paragraph(
        "This document is strictly confidential. Do not share outside the DBA role.",
        ParagraphStyle("footer", parent=styles["Normal"],
                        textColor=colors.grey, fontSize=8)
    ))

    doc.build(elements)
    print(f"PDF saved: {pdf_path}")
    return pdf_path


# ── DOCX ─────────────────────────────────────────────────────────────────────

def generate_docx(employees):
    from docx import Document
    from docx.shared import Pt, RGBColor, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_ALIGN_VERTICAL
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

    doc = Document()

    # margins
    for section in doc.sections:
        section.left_margin   = Cm(2)
        section.right_margin  = Cm(2)
        section.top_margin    = Cm(2)
        section.bottom_margin = Cm(2)

    # title
    h = doc.add_heading("Bahria University AI Center", level=1)
    h.runs[0].font.color.rgb = RGBColor(0x1B, 0x2A, 0x6B)

    sub = doc.add_paragraph("HR Management System — Employee Credentials")
    sub.runs[0].font.size  = Pt(11)
    sub.runs[0].font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

    warn = doc.add_paragraph(
        f"Generated: {date.today().strftime('%d %B %Y')}    |    CONFIDENTIAL — DBA Use Only"
    )
    warn.runs[0].font.color.rgb = RGBColor(0xDC, 0x26, 0x26)
    warn.runs[0].font.size = Pt(9)
    doc.add_paragraph()

    # table
    headers = ["#", "Full Name", "PIN", "Password", "Role", "Designation", "Department", "Status"]
    table   = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"

    # header row
    hdr = table.rows[0]
    for i, text in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = text
        run  = cell.paragraphs[0].runs[0]
        run.bold            = True
        run.font.color.rgb  = RGBColor(0xFF, 0xFF, 0xFF)
        run.font.size       = Pt(9)
        set_cell_bg(cell, "1B2A6B")

    # data rows
    for idx, e in enumerate(employees):
        row  = table.add_row()
        vals = [str(e["id"]), e["name"], e["pin"], e["password"],
                e["role"], e["designation"], e["department"], e["status"]]
        bg   = "EEF2FF" if idx % 2 == 0 else "FFFFFF"
        for i, val in enumerate(vals):
            cell     = row.cells[i]
            cell.text = val
            run       = cell.paragraphs[0].runs[0]
            run.font.size = Pt(8.5)
            if i == 3:  # password column
                run.font.name = "Courier New"
                set_cell_bg(cell, "FEF3C7")
            else:
                set_cell_bg(cell, bg)

    doc.add_paragraph()
    note = doc.add_paragraph(
        "This document is strictly confidential. Do not share outside the DBA role."
    )
    note.runs[0].font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    note.runs[0].font.size = Pt(8)

    docx_path = DOCS_DIR / "employee_credentials.docx"
    doc.save(str(docx_path))
    print(f"DOCX saved: {docx_path}")
    return docx_path


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    employees = get_employee_data()
    print(f"Generating credentials doc for {len(employees)} employees...")
    generate_pdf(employees)
    generate_docx(employees)
    print("Done.")
