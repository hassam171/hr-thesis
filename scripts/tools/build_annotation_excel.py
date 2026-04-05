"""
Build the resume annotation Excel file.

Creates docs/resume_annotation_template.xlsx with two sheets:
  Sheet 1 "Annotations"  — 60 rows, one per resume, pre-filled where possible
  Sheet 2 "Column Guide" — explains every column with format + example

Pre-filled automatically:
  id, domain, role, file_name, file_path — from resume_list.json
  expected_flags — auto-detected gaps and date inconsistencies from PDF text

Everything else left blank for the annotator.

Usage:
    python scripts/tools/build_annotation_excel.py

Author: Hassam Kafeel
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import openpyxl
from openpyxl.styles import (Alignment, Border, Font, PatternFill, Side,
                              GradientFill)
from openpyxl.utils import get_column_letter

BASE_DIR  = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

LIST_PATH = BASE_DIR / "data" / "ground_truth" / "resume_extraction" / "resume_list.json"
OUT_PATH  = BASE_DIR / "docs" / "resume_annotation_template.xlsx"

# ── colours ───────────────────────────────────────────────────────────────────
NAVY      = "1B2A6B"
GOLD      = "C9A84C"
WHITE     = "FFFFFF"
LIGHT_BLU = "EEF2FF"
LIGHT_YEL = "FEF9E7"
LIGHT_GRN = "F0FFF4"
LIGHT_RED = "FFF5F5"
LIGHT_GRY = "F8FAFC"
ORANGE    = "FFF3E0"
PURPLE    = "F3E8FF"
MID_GRY   = "CBD5E1"

# ── column definitions ────────────────────────────────────────────────────────
# (header, width, fill_colour, section)
COLUMNS = [
    # Identity
    ("id",                  6,  LIGHT_GRY, "identity"),
    ("domain",             18,  LIGHT_GRY, "identity"),
    ("role",               28,  LIGHT_GRY, "identity"),
    ("file_name",          35,  LIGHT_GRY, "identity"),
    ("file_path",          50,  LIGHT_GRY, "identity"),
    # Basic Info
    ("name",               22,  LIGHT_BLU, "basic_info"),
    ("email",              28,  LIGHT_BLU, "basic_info"),
    ("phone",              18,  LIGHT_BLU, "basic_info"),
    ("location",           16,  LIGHT_BLU, "basic_info"),
    ("linkedin",           32,  LIGHT_BLU, "basic_info"),
    ("github",             28,  LIGHT_BLU, "basic_info"),
    ("portfolio",          28,  LIGHT_BLU, "basic_info"),
    # Education
    ("degrees",            45,  LIGHT_GRN, "education"),
    ("certifications",     40,  LIGHT_GRN, "education"),
    ("courses",            35,  LIGHT_GRN, "education"),
    ("publications",       40,  LIGHT_GRN, "education"),
    # Experience
    ("jobs",               60,  LIGHT_YEL, "experience"),
    ("projects",           45,  LIGHT_YEL, "experience"),
    # Skills
    ("skills_technical",   40,  ORANGE,    "skills"),
    ("skills_tools",       35,  ORANGE,    "skills"),
    ("skills_soft",        28,  ORANGE,    "skills"),
    ("skills_languages",   22,  ORANGE,    "skills"),
    # Self Evaluation
    ("self_eval_heading",  22,  PURPLE,    "self_evaluation"),
    ("self_eval_text",     60,  PURPLE,    "self_evaluation"),
    # Flags & Notes
    ("expected_flags",     50,  LIGHT_RED, "flags"),
    ("annotator_notes",    40,  LIGHT_GRY, "flags"),
]

# Section header colours
SECTION_COLOURS = {
    "identity":       ("94A3B8", WHITE),
    "basic_info":     (NAVY,     WHITE),
    "education":      ("16A34A", WHITE),
    "experience":     ("D97706", WHITE),
    "skills":         ("EA580C", WHITE),
    "self_evaluation":("7C3AED", WHITE),
    "flags":          ("DC2626", WHITE),
}

SECTION_LABELS = {
    "identity":       "IDENTITY",
    "basic_info":     "BASIC INFO",
    "education":      "EDUCATION",
    "experience":     "EXPERIENCE",
    "skills":         "SKILLS",
    "self_evaluation":"SELF EVALUATION",
    "flags":          "FLAGS & NOTES",
}

# ── column guide content ───────────────────────────────────────────────────────
GUIDE = [
    ("id",                "Identity", "Auto-filled. Resume number 1–60.", "1"),
    ("domain",            "Identity", "Auto-filled. Top-level folder the PDF lives in.", "Finance CVs"),
    ("role",              "Identity", "Auto-filled. Sub-folder / job role.", "Assistant manager finance"),
    ("file_name",         "Identity", "Auto-filled. PDF filename.", "Abeela Samreen.pdf"),
    ("file_path",         "Identity", "Auto-filled. Full path to the PDF on disk.", "C:\\...\\Abeela Samreen.pdf"),

    ("name",              "Basic Info", "Candidate's full name as written on resume.", "Abeela Samreen"),
    ("email",             "Basic Info", "Primary email address.", "abeela@gmail.com"),
    ("phone",             "Basic Info", "Phone / mobile number.", "0323-4039403"),
    ("location",          "Basic Info", "City or country if mentioned.", "Lahore"),
    ("linkedin",          "Basic Info", "LinkedIn URL or handle. Blank if not present.", "linkedin.com/in/abeela"),
    ("github",            "Basic Info", "GitHub URL or handle. Blank if not present.", "github.com/abeela"),
    ("portfolio",         "Basic Info", "Any other URL (personal site, Kaggle, Behance). Comma-separated if multiple. Blank if none.", "abeela.com, kaggle.com/abeela"),

    ("degrees",           "Education",
     "One degree per entry. Pipe-separated fields: Degree|Field|Institution|Year|GPA|ThesisTitle\n"
     "Multiple degrees separated by semicolon.\n"
     "GPA and ThesisTitle can be blank (just leave empty between pipes).\n"
     "ThesisTitle = FYP / Final Year Project / Dissertation title if mentioned under that degree.",
     "MBA|Finance|Punjab University|2019|3.5|\nBS|CS|FAST|2017||Sentiment Analysis Tool\n"
     "(Multiple: MBA|Finance|PU|2019||; BS|CS|FAST|2017||FYP title)"),

    ("certifications",    "Education",
     "Name|Issuer|Year. Multiple separated by semicolon. Issuer and Year can be blank.",
     "AWS Solutions Architect|Amazon|2023; ACCA|ICAP|"),

    ("courses",           "Education",
     "Short course or training names. Comma-separated. Blank if none.\n"
     "Includes: Udemy courses, Coursera, relevant coursework listed by candidate.",
     "Machine Learning by Andrew Ng, Data Analysis with Python"),

    ("publications",      "Education",
     "Title|Venue|Year. Multiple separated by semicolon. Blank if none.",
     "Deep Learning for NLP|IEEE Conference|2023"),

    ("jobs",              "Experience",
     "One job per entry: Title|Company|Start|End|Type\n"
     "Multiple jobs separated by semicolon.\n"
     "Start/End format: YYYY-MM or YYYY or Present.\n"
     "Type values: full-time / part-time / internship / volunteer / freelance",
     "Program Manager|ASMAN Foundation|2021-05|2024-08|full-time; Cashier|Dollar East|2019-04|2021-02|full-time"),

    ("projects",          "Experience",
     "Name|TechStack|Context. Multiple separated by semicolon.\n"
     "TechStack = comma-separated technologies.\n"
     "Context: academic / personal / professional",
     "QA Framework|Selenium,Python|academic; Portfolio Site|React,Node.js|personal"),

    ("skills_technical",  "Skills",
     "Programming languages, frameworks, ML/AI libraries. Comma-separated.\n"
     "Examples: Python, SQL, TensorFlow, Django, React, IFRS, Financial Modelling",
     "Python, SQL, TensorFlow, Scikit-learn, Django"),

    ("skills_tools",      "Skills",
     "Software, platforms, IDEs, DevOps tools. Comma-separated.\n"
     "Examples: Git, Docker, Jira, AWS, SAP, QuickBooks, Excel, Power BI",
     "Git, Docker, Jira, AWS, SAP, MS Office"),

    ("skills_soft",       "Skills",
     "ONLY fill if candidate explicitly lists soft skills (not inferred).\n"
     "Comma-separated. Leave blank if not listed.",
     "Leadership, Communication, Problem Solving"),

    ("skills_languages",  "Skills",
     "Spoken / written human languages. Comma-separated.\n"
     "Default assumption: English, Urdu — only fill if stated.",
     "English, Urdu, Arabic"),

    ("self_eval_heading", "Self Evaluation",
     "The exact heading word(s) used in the resume.\n"
     "Common: Objective, Career Objective, Summary, Professional Summary,\n"
     "Profile, About Me, Personal Statement, Career Statement, Career Highlights.\n"
     "Leave blank if no such section exists.",
     "Career Objective"),

    ("self_eval_text",    "Self Evaluation",
     "Paste the full paragraph verbatim as written by the candidate.\n"
     "Leave blank if no self-evaluation section found.",
     "To leverage my diverse experience in the social sector..."),

    ("expected_flags",    "Flags",
     "Auto-filled where possible (gaps, date issues). Add or edit manually.\n"
     "Types:\n"
     "  gap: <description>        — employment gap > 6 months\n"
     "  anomaly: <description>    — experience claim vs graduation contradiction\n"
     "  mismatch: <description>   — skill listed with no supporting experience\n"
     "  incomplete: <description> — critical missing field\n"
     "  dates: <description>      — inconsistent or impossible dates\n"
     "Multiple flags separated by semicolon. Leave blank if resume is clean.",
     "gap: 20-month gap Jan 2021 – Sep 2022; mismatch: TensorFlow listed but no ML experience"),

    ("annotator_notes",   "Flags",
     "Any decision you were unsure about while annotating.\n"
     "Researcher reviews these before finalising ground truth.\n"
     "Leave blank if all decisions were clear.",
     "Counted volunteer NGO work as full-time — no clear indication of unpaid"),
]


# ── auto-fill fields from PDF text ───────────────────────────────────────────
# Colour used for auto-filled cells so annotator knows what was guessed
AUTO_FILL_COLOUR = "D1FAE5"   # light green — auto-filled, verify and edit if wrong
AUTO_FLAG_COLOUR = "FED7AA"   # light orange — auto-detected flag


def _auto_fill_from_pdf(file_path: str) -> dict:
    """
    Extract as many fields as possible from the PDF text using regex.
    Returns a dict of column_name → value for every field we can guess.
    Annotator verifies and corrects — nothing is assumed to be perfect.
    """
    try:
        from src.utils.document_parser import extract_text_from_file
        text = extract_text_from_file(file_path)
    except Exception:
        return {}

    result = {}

    # ── name: first non-empty line that looks like a person's name ────────────
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    for line in lines[:5]:
        # Skip lines that look like job titles, emails, phones, or URLs
        if (re.search(r"[@:/]", line) or
                re.search(r"\d{5,}", line) or
                len(line.split()) > 5 or
                len(line) < 3):
            continue
        result["name"] = line
        break

    # ── email ─────────────────────────────────────────────────────────────────
    m = re.search(r"[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}", text)
    if m:
        result["email"] = m.group(0)

    # ── phone — Pakistani + international formats ─────────────────────────────
    m = re.search(
        r"(?:\+92|0092)?[-.\s]?(?:3\d{2})[-.\s]?\d{7}"
        r"|(?:\+\d{1,3}[-.\s]?)?\(?\d{3,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{4}",
        text,
    )
    if m:
        result["phone"] = m.group(0).strip()

    # ── linkedin ──────────────────────────────────────────────────────────────
    m = re.search(r"(?:linkedin\.com/in/|linkedin:\s*)[\w-]+", text, re.IGNORECASE)
    if m:
        result["linkedin"] = m.group(0)

    # ── github ────────────────────────────────────────────────────────────────
    m = re.search(r"(?:github\.com/|github:\s*)[\w-]+", text, re.IGNORECASE)
    if m:
        result["github"] = m.group(0)

    # ── location: city names common in Pakistani resumes ─────────────────────
    cities = [
        "Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad",
        "Multan", "Peshawar", "Quetta", "Sialkot", "Gujranwala",
        "Hyderabad", "Abbottabad", "Bahawalpur", "Sargodha",
    ]
    for city in cities:
        if re.search(r"\b" + city + r"\b", text, re.IGNORECASE):
            result["location"] = city
            break

    # ── self-eval heading: detect common heading words ────────────────────────
    heading_patterns = [
        r"\bCareer\s+Objective\b",
        r"\bProfessional\s+Objective\b",
        r"\bObjective\b",
        r"\bProfessional\s+Summary\b",
        r"\bExecutive\s+Summary\b",
        r"\bSummary\b",
        r"\bProfessional\s+Profile\b",
        r"\bCareer\s+Profile\b",
        r"\bProfile\b",
        r"\bAbout\s+Me\b",
        r"\bPersonal\s+Statement\b",
        r"\bCareer\s+Statement\b",
        r"\bCareer\s+Highlights\b",
        r"\bIntroduction\b",
    ]
    for pat in heading_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            result["self_eval_heading"] = m.group(0).strip()
            # Try to grab the paragraph after the heading
            after = text[m.end():].strip()
            # Take up to 500 chars or until the next all-caps heading
            para_match = re.split(r"\n[A-Z][A-Z\s]{3,}\n", after)
            para = para_match[0].strip()[:500] if para_match else after[:500]
            if len(para) > 20:
                result["self_eval_text"] = para
            break

    # ── skills: scan for common technical keywords ────────────────────────────
    tech_keywords = [
        "Python", "Java", "C\\+\\+", "C#", "SQL", "R\\b", "JavaScript",
        "TypeScript", "PHP", "Swift", "Kotlin", "Go\\b", "Ruby",
        "TensorFlow", "PyTorch", "Scikit-learn", "Pandas", "Numpy",
        "Keras", "OpenCV", "NLTK", "spaCy", "Transformers",
        "Django", "Flask", "FastAPI", "React", "Angular", "Vue",
        "Node\\.js", "Spring", "Laravel", "Express",
        "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
        "Data Analysis", "Data Science", "Statistics",
        "IFRS", "Financial Modelling", "Accounting", "Auditing",
        "SAP", "Oracle", "QuickBooks", "Tally",
        "HTML", "CSS", "Bootstrap", "REST API", "GraphQL",
        "MongoDB", "PostgreSQL", "MySQL", "SQLite", "Redis",
        "AWS", "Azure", "GCP", "Docker", "Kubernetes",
    ]
    tool_keywords = [
        "Git", "GitHub", "GitLab", "Jira", "Trello", "Slack",
        "VS Code", "PyCharm", "Jupyter", "Postman", "Linux",
        "Excel", "PowerPoint", "Word", "MS Office", "Microsoft Office",
        "Power BI", "Tableau", "Figma", "AutoCAD",
        "Windows Server", "Nginx", "Apache",
    ]
    found_tech  = []
    found_tools = []
    for kw in tech_keywords:
        if re.search(r"\b" + kw + r"\b", text, re.IGNORECASE):
            found_tech.append(re.sub(r"\\b|\\+|\\.", lambda m: {"\\b":"","\\+":"+","\\.":"."}.get(m.group(0),m.group(0)), kw))
    for kw in tool_keywords:
        if re.search(r"\b" + kw + r"\b", text, re.IGNORECASE):
            found_tools.append(kw)

    if found_tech:
        result["skills_technical"] = ", ".join(dict.fromkeys(found_tech))
    if found_tools:
        result["skills_tools"] = ", ".join(dict.fromkeys(found_tools))

    # ── spoken languages ──────────────────────────────────────────────────────
    lang_hits = []
    for lang in ["English", "Urdu", "Arabic", "French", "Chinese", "German", "Persian"]:
        if re.search(r"\b" + lang + r"\b", text, re.IGNORECASE):
            lang_hits.append(lang)
    if lang_hits:
        result["skills_languages"] = ", ".join(lang_hits)

    return result


# ── auto-detect flags from PDF text ───────────────────────────────────────────

def _parse_date(s: str) -> datetime | None:
    for fmt in ("%Y-%m", "%Y", "%d-%b-%Y", "%b-%Y", "%m/%Y"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except Exception:
            pass
    return None

def _detect_flags(file_path: str) -> str:
    """
    Auto-detect Type 1 (gaps) and Type 5 (date inconsistency) from PDF text.
    Returns semicolon-separated flag strings, or empty string.
    """
    try:
        from src.utils.document_parser import extract_text_from_file
        text = extract_text_from_file(file_path)
    except Exception:
        return ""

    flags = []

    # Find date ranges in text: patterns like "Jan 2020 - Dec 2022" or "2020 - 2022"
    date_pattern = re.findall(
        r"(\d{1,2}[-/]\w+[-/]\d{4}|\w+[-\s]\d{4}|\d{4})\s*[-–—to]+\s*"
        r"(\d{1,2}[-/]\w+[-/]\d{4}|\w+[-\s]\d{4}|\d{4}|[Pp]resent|[Cc]urrent)",
        text,
    )

    parsed_ranges = []
    for start_s, end_s in date_pattern:
        start_d = _parse_date(start_s)
        if not start_d:
            continue
        if end_s.lower() in ("present", "current"):
            end_d = datetime.now()
        else:
            end_d = _parse_date(end_s)
        if start_d and end_d:
            if end_d < start_d:
                flags.append(
                    f"dates: end date {end_d.year} before start {start_d.year}"
                )
            else:
                parsed_ranges.append((start_d, end_d))

    # Sort by start date and look for gaps > 6 months
    parsed_ranges.sort(key=lambda x: x[0])
    for i in range(len(parsed_ranges) - 1):
        gap_months = (
            (parsed_ranges[i+1][0].year - parsed_ranges[i][1].year) * 12
            + (parsed_ranges[i+1][0].month - parsed_ranges[i][1].month)
        )
        if gap_months > 6:
            flags.append(
                f"gap: {gap_months}-month gap "
                f"{parsed_ranges[i][1].strftime('%b %Y')} – "
                f"{parsed_ranges[i+1][0].strftime('%b %Y')}"
            )

    return "; ".join(flags)


# ── build Excel ───────────────────────────────────────────────────────────────

def thin_border():
    s = Side(style="thin", color=MID_GRY)
    return Border(left=s, right=s, top=s, bottom=s)

def make_fill(hex_col):
    return PatternFill(fill_type="solid", fgColor=hex_col)


def build_annotation_sheet(ws, resume_list: list[dict]) -> None:
    # ── Section header row (row 1) ─────────────────────────────────────────────
    ws.row_dimensions[1].height = 18
    col_sections = [c[3] for c in COLUMNS]
    i = 0
    while i < len(col_sections):
        sec = col_sections[i]
        j   = i
        while j < len(col_sections) and col_sections[j] == sec:
            j += 1
        # Merge i+1 to j (1-indexed)
        if j - i > 1:
            ws.merge_cells(
                start_row=1, start_column=i+1,
                end_row=1,   end_column=j,
            )
        cell = ws.cell(row=1, column=i+1)
        cell.value = SECTION_LABELS[sec]
        bg, fg = SECTION_COLOURS[sec]
        cell.fill      = make_fill(bg)
        cell.font      = Font(bold=True, color=fg, size=9)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border    = thin_border()
        i = j

    # ── Column header row (row 2) ──────────────────────────────────────────────
    ws.row_dimensions[2].height = 22
    for col_i, (header, width, fill, section) in enumerate(COLUMNS, 1):
        cell           = ws.cell(row=2, column=col_i, value=header)
        cell.fill      = make_fill(fill)
        cell.font      = Font(bold=True, size=9, color="1E293B")
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=False)
        cell.border    = thin_border()
        ws.column_dimensions[get_column_letter(col_i)].width = width

    # ── Data rows ──────────────────────────────────────────────────────────────
    headers = [c[0] for c in COLUMNS]

    # Column index lookup for hyperlink placement
    header_to_col = {c[0]: i+1 for i, c in enumerate(COLUMNS)}

    for row_i, entry in enumerate(resume_list, 3):
        ws.row_dimensions[row_i].height = 20

        # Auto-fill from PDF text
        auto = _auto_fill_from_pdf(entry["file_path"])
        # Auto-detect flags
        flags_auto = _detect_flags(entry["file_path"])

        # Build row values — identity pre-filled, auto-fill fields from PDF
        row_values = {
            "id":               entry["id"],
            "domain":           entry["domain"],
            "role":             entry["role"],
            "file_name":        entry["file_name"],
            "file_path":        entry["file_path"],
            # Auto-filled from PDF — green cells
            "name":             auto.get("name", ""),
            "email":            auto.get("email", ""),
            "phone":            auto.get("phone", ""),
            "location":         auto.get("location", ""),
            "linkedin":         auto.get("linkedin", ""),
            "github":           auto.get("github", ""),
            "skills_technical": auto.get("skills_technical", ""),
            "skills_tools":     auto.get("skills_tools", ""),
            "skills_languages": auto.get("skills_languages", ""),
            "self_eval_heading":auto.get("self_eval_heading", ""),
            "self_eval_text":   auto.get("self_eval_text", ""),
            # Flags — orange cells
            "expected_flags":   flags_auto,
        }

        # Track which fields were auto-filled (not identity, not blank)
        auto_filled_cols = {
            k for k, v in row_values.items()
            if v and k not in ("id","domain","role","file_name","file_path","expected_flags")
        }

        for col_i, (header, width, fill, section) in enumerate(COLUMNS, 1):
            val  = row_values.get(header, "")
            cell = ws.cell(row=row_i, column=col_i, value=val)
            cell.font      = Font(size=9)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border    = thin_border()

            # Identity columns — grey italic, not editable
            if section == "identity":
                cell.fill = make_fill(LIGHT_GRY)
                cell.font = Font(size=9, color="64748B", italic=True)

            # Auto-filled fields — light green background
            elif header in auto_filled_cols:
                cell.fill = make_fill(AUTO_FILL_COLOUR)
                cell.font = Font(size=9, color="065F46")  # dark green text

            # Auto-detected flags — orange background
            elif header == "expected_flags" and val:
                cell.fill = make_fill(AUTO_FLAG_COLOUR)
                cell.font = Font(size=9, color="92400E")

            # Everything else — normal section colour
            else:
                cell.fill = make_fill(fill)

        # ── clickable hyperlink on file_name column ───────────────────────────
        fn_col  = header_to_col["file_name"]
        fn_cell = ws.cell(row=row_i, column=fn_col)
        # Convert Windows path to file:/// URI
        uri = "file:///" + entry["file_path"].replace("\\", "/")
        fn_cell.hyperlink = uri
        fn_cell.value     = entry["file_name"]
        fn_cell.font      = Font(size=9, color="1D4ED8", underline="single",
                                 italic=True)
        fn_cell.fill      = make_fill(LIGHT_GRY)

    # ── Freeze panes ──────────────────────────────────────────────────────────
    ws.freeze_panes = "F3"   # freeze identity columns + both header rows

    # ── Auto filter on header row ─────────────────────────────────────────────
    ws.auto_filter.ref = f"A2:{get_column_letter(len(COLUMNS))}2"


def build_guide_sheet(ws) -> None:
    ws.sheet_view.showGridLines = False

    # Title
    ws.merge_cells("A1:E1")
    title = ws.cell(row=1, column=1,
                    value="Resume Annotation — Column Guide")
    title.font      = Font(bold=True, size=14, color=NAVY)
    title.alignment = Alignment(horizontal="left", vertical="center")
    title.fill      = make_fill("EEF2FF")
    ws.row_dimensions[1].height = 30

    # Sub-title
    ws.merge_cells("A2:E2")
    sub = ws.cell(row=2, column=1,
                  value="Reference: docs/resume_annotation_guide.md   |   Keep this sheet open while annotating")
    sub.font      = Font(italic=True, size=9, color="64748B")
    sub.alignment = Alignment(horizontal="left")
    ws.row_dimensions[2].height = 16

    # Header row
    headers = ["Column", "Section", "What to put here", "Format / Rules", "Example"]
    widths  = [22, 16, 45, 65, 55]
    ws.row_dimensions[3].height = 20
    for i, (h, w) in enumerate(zip(headers, widths), 1):
        cell           = ws.cell(row=3, column=i, value=h)
        cell.fill      = make_fill(NAVY)
        cell.font      = Font(bold=True, color=WHITE, size=10)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border    = thin_border()
        ws.column_dimensions[get_column_letter(i)].width = w

    # Guide rows
    section_fills = {
        "Identity":       LIGHT_GRY,
        "Basic Info":     LIGHT_BLU,
        "Education":      LIGHT_GRN,
        "Experience":     LIGHT_YEL,
        "Skills":         ORANGE,
        "Self Evaluation":PURPLE,
        "Flags":          LIGHT_RED,
    }

    for row_i, (col_name, section, description, example) in enumerate(GUIDE, 4):
        ws.row_dimensions[row_i].height = 55
        fill_col = section_fills.get(section, LIGHT_GRY)

        values = [col_name, section, description, "", example]
        for col_i, val in enumerate(values, 1):
            cell = ws.cell(row=row_i, column=col_i, value=val)
            cell.fill      = make_fill(fill_col if col_i <= 2 else WHITE)
            cell.font      = Font(size=9, bold=(col_i == 1))
            cell.alignment = Alignment(vertical="top", wrap_text=True,
                                       horizontal="left")
            cell.border    = thin_border()

        # Description in col 3 — slightly dimmer
        desc_cell      = ws.cell(row=row_i, column=3)
        desc_cell.font = Font(size=9, color="374151")

        # Example in col 5 — monospace, slightly coloured
        ex_cell       = ws.cell(row=row_i, column=5)
        ex_cell.font  = Font(size=8, name="Courier New", color="1E40AF")
        ex_cell.fill  = make_fill("EFF6FF")

    # Separator between sections
    prev_section = None
    for row_i, (_, section, _, _) in enumerate(GUIDE, 4):
        if section != prev_section and prev_section is not None:
            for col_i in range(1, 6):
                c = ws.cell(row=row_i, column=col_i)
                c.border = Border(
                    top=Side(style="medium", color=NAVY),
                    left=c.border.left, right=c.border.right,
                    bottom=c.border.bottom,
                )
        prev_section = section

    # Flag types box at the bottom
    last_row = len(GUIDE) + 5
    ws.merge_cells(f"A{last_row}:E{last_row}")
    hdr = ws.cell(row=last_row, column=1, value="FLAG TYPES — expected_flags column")
    hdr.font = Font(bold=True, size=10, color=WHITE)
    hdr.fill = make_fill("DC2626")
    hdr.alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[last_row].height = 20

    flag_rows = [
        ("gap:",        "Employment gap > 6 months between jobs",
         "gap: 20-month gap Jan 2021 – Sep 2022"),
        ("anomaly:",    "Experience claim contradicts graduation year",
         "anomaly: claims 8yr Python exp but graduated 2022"),
        ("mismatch:",   "Skill listed but zero evidence in experience",
         "mismatch: TensorFlow listed but no ML work in any job"),
        ("incomplete:", "Critical field missing",
         "incomplete: no email or phone found"),
        ("dates:",      "End date before start date, or overlapping",
         "dates: end 2019 before start 2021 at XYZ Corp"),
    ]
    for i, (flag_type, meaning, example) in enumerate(flag_rows):
        r = last_row + 1 + i
        ws.row_dimensions[r].height = 30
        ws.cell(r, 1, flag_type).font  = Font(bold=True, size=9, name="Courier New", color="DC2626")
        ws.cell(r, 1).fill             = make_fill(LIGHT_RED)
        ws.cell(r, 2, meaning).font    = Font(size=9)
        ws.cell(r, 2).fill             = make_fill(WHITE)
        ws.merge_cells(f"C{r}:E{r}")
        ws.cell(r, 3, example).font    = Font(size=8, name="Courier New", color="1E40AF")
        ws.cell(r, 3).fill             = make_fill("EFF6FF")
        ws.cell(r, 3).alignment        = Alignment(wrap_text=True, vertical="top")
        for col_i in range(1, 6):
            ws.cell(r, col_i).border   = thin_border()


def main() -> None:
    if not LIST_PATH.exists():
        print("ERROR: resume_list.json not found. Run build_resume_list.py first.")
        sys.exit(1)

    resume_list = json.loads(LIST_PATH.read_text(encoding="utf-8"))
    print(f"Building Excel for {len(resume_list)} resumes...")
    print("Auto-detecting flags from PDFs (takes ~30 seconds)...")

    wb = openpyxl.Workbook()

    # Sheet 1: Annotations
    ws_ann = wb.active
    ws_ann.title = "Annotations"
    ws_ann.sheet_view.showGridLines = False
    build_annotation_sheet(ws_ann, resume_list)

    # Sheet 2: Column Guide
    ws_guide = wb.create_sheet("Column Guide")
    build_guide_sheet(ws_guide)

    # Make Column Guide the default visible sheet but start on Annotations
    wb.active = ws_ann

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(OUT_PATH))
    print(f"\nSaved: {OUT_PATH}")
    print(f"\nColour legend:")
    print(f"  Green  cells = auto-filled from PDF — verify and correct if wrong")
    print(f"  Orange cells = auto-detected flags — edit/delete as needed")
    print(f"  Grey   cells = pre-filled identity — do not edit")
    print(f"  Blue underline file_name = click to open PDF")
    print(f"\nNext: open the file, keep 'Column Guide' sheet on the side,")
    print(f"      click the file_name link to open each PDF,")
    print(f"      verify green cells, fill blank cells, then move to next row.")


if __name__ == "__main__":
    main()
