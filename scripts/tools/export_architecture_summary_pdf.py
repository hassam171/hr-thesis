from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "thesis" / "architecture_summary_langgraph.md"
OUT = ROOT / "docs" / "thesis" / "architecture_summary_langgraph.pdf"


def _to_html(md_line: str) -> str:
    text = md_line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # basic markdown inline support
    text = text.replace("**", "<b>", 1).replace("**", "</b>", 1) if text.count("**") >= 2 else text
    text = text.replace("`", "<font name='Courier'>", 1).replace("`", "</font>", 1) if text.count("`") >= 2 else text
    return text


def build() -> None:
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, spaceBefore=10, spaceAfter=8)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, spaceBefore=8, spaceAfter=6)
    h3 = ParagraphStyle("H3", parent=styles["Heading3"], fontSize=11, spaceBefore=6, spaceAfter=4)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=4)
    bullet = ParagraphStyle("Bullet", parent=body, leftIndent=14, firstLineIndent=-8)

    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title="Architecture Summary: Multi-Agent HR Intelligence Platform",
    )

    story = []
    for raw in SRC.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            story.append(Spacer(1, 6))
            continue
        if line.startswith("# "):
            story.append(Paragraph(_to_html(line[2:].strip()), h1))
            continue
        if line.startswith("## "):
            story.append(Paragraph(_to_html(line[3:].strip()), h2))
            continue
        if line.startswith("### "):
            story.append(Paragraph(_to_html(line[4:].strip()), h3))
            continue
        if line.startswith("- "):
            story.append(Paragraph(f"• {_to_html(line[2:].strip())}", bullet))
            continue
        story.append(Paragraph(_to_html(line), body))

    doc.build(story)
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    build()

