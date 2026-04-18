"""
Convert project .txt files to PDF using reportlab.

Usage:
    pip install reportlab
    python scripts/tools/convert_projects_to_pdf.py

Input:  data/datasets/projects/raw/*.txt
Output: data/datasets/projects/pdf/*.pdf

Author: Hassam Kafeel
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

RAW_DIR = ROOT / "data" / "datasets" / "projects" / "raw"
PDF_DIR = ROOT / "data" / "datasets" / "projects" / "pdf"
PDF_DIR.mkdir(parents=True, exist_ok=True)


def convert_all() -> int:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
        from reportlab.lib import colors
    except ImportError:
        print("reportlab not installed. Run: pip install reportlab")
        return 0

    txt_files = sorted(RAW_DIR.glob("*.txt"))
    if not txt_files:
        print(f"No .txt files found in {RAW_DIR}")
        return 0

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "Title",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        alignment=1,  # center
        spaceAfter=4,
    )
    header_style = ParagraphStyle(
        "Header",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.darkblue,
        spaceBefore=6,
        spaceAfter=2,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=7.5,
        leading=10,
        spaceAfter=1,
    )

    converted = 0
    for txt_file in txt_files:
        out_pdf = PDF_DIR / f"{txt_file.stem}.pdf"
        if out_pdf.exists():
            print(f"  SKIP {txt_file.name} (already converted)")
            continue

        try:
            text = txt_file.read_text(encoding="utf-8")
            lines = text.split("\n")

            doc = SimpleDocTemplate(
                str(out_pdf),
                pagesize=A4,
                leftMargin=15*mm,
                rightMargin=15*mm,
                topMargin=15*mm,
                bottomMargin=15*mm,
            )

            story = []
            for line in lines:
                stripped = line.strip()
                if not stripped:
                    story.append(Spacer(1, 2))
                    continue

                if "=" * 20 in stripped:
                    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
                elif stripped.startswith("SECTION"):
                    story.append(Paragraph(stripped.replace("&", "&amp;"), header_style))
                elif "XYZ ENGINEERING" in stripped or "PROJECT STATUS REPORT" in stripped:
                    story.append(Paragraph(stripped.replace("&", "&amp;"), title_style))
                else:
                    # Escape XML special chars
                    safe = stripped.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                    story.append(Paragraph(safe, body_style))

            doc.build(story)
            print(f"  OK  {txt_file.name} → {out_pdf.name}")
            converted += 1

        except Exception as exc:
            print(f"  ERR {txt_file.name}: {exc}")

    return converted


if __name__ == "__main__":
    print(f"Converting project files to PDF...")
    print(f"Source: {RAW_DIR}")
    print(f"Output: {PDF_DIR}")
    print()
    n = convert_all()
    print(f"\nDone. {n} files converted.")
