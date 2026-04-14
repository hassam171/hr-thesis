"""
Excel Annotation → JSONL Converter

Reads docs/resume_annotation_template.xlsx and converts all annotated rows
into data/ground_truth/scoring/resumes_annotated.jsonl

Each JSONL line is one resume with structured sections matching the
5-section scoring schema (basic_info, education, experience, skills, self_evaluation).

Usage:
    python scripts/tools/excel_to_jsonl.py

Output:
    data/ground_truth/scoring/resumes_annotated.jsonl

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
from pathlib import Path

import openpyxl

BASE_DIR   = Path(__file__).resolve().parents[2]
EXCEL_PATH = BASE_DIR / "docs" / "resume_annotation_template.xlsx"
OUT_PATH   = BASE_DIR / "data" / "ground_truth" / "scoring" / "resumes_annotated.jsonl"


def _clean(val) -> str:
    """Coerce cell value to clean string."""
    if val is None:
        return ""
    return str(val).strip()


def _split_list(val: str, sep: str = ";") -> list[str]:
    """Split a semicolon-separated cell into a cleaned list."""
    if not val:
        return []
    return [x.strip() for x in val.split(sep) if x.strip()]


def convert() -> None:
    print(f"Reading: {EXCEL_PATH}")
    wb = openpyxl.load_workbook(str(EXCEL_PATH))
    ws = wb["Annotations"]

    # Build header → column index map from row 2
    headers: dict[str, int] = {}
    for c in range(1, ws.max_column + 1):
        val = ws.cell(2, c).value
        if val:
            headers[val] = c

    records = []
    for r in range(3, ws.max_row + 1):
        rid = ws.cell(r, headers["id"]).value
        if not rid:
            continue

        def get(col: str) -> str:
            return _clean(ws.cell(r, headers.get(col, 0)).value)

        record = {
            "resume_id": f"r{int(rid):03d}",
            "domain":    get("domain"),
            "role":      get("role"),
            "file_name": get("file_name"),
            "file_path": get("file_path"),

            # ── basic_info section ─────────────────────────────────────────
            "basic_info": {
                "name":      get("name"),
                "email":     get("email"),
                "phone":     get("phone"),
                "location":  get("location"),
                "linkedin":  get("linkedin"),
                "github":    get("github"),
                "portfolio": get("portfolio"),
            },

            # ── education section ──────────────────────────────────────────
            "education": {
                "degrees":        get("degrees"),
                "certifications": get("certifications"),
                "courses":        get("courses"),
                "publications":   get("publications"),
            },

            # ── experience section ─────────────────────────────────────────
            "experience": {
                "jobs":     get("jobs"),
                "projects": get("projects"),
            },

            # ── skills section ─────────────────────────────────────────────
            "skills": {
                "technical": get("skills_technical"),
                "tools":     get("skills_tools"),
                "soft":      get("skills_soft"),
                "languages": get("skills_languages"),
            },

            # ── self_evaluation section ────────────────────────────────────
            "self_evaluation": {
                "heading": get("self_eval_heading"),
                "text":    get("self_eval_text"),
            },

            # ── metadata ──────────────────────────────────────────────────
            "expected_flags":   get("expected_flags"),
            "annotator_notes":  get("annotator_notes"),
        }
        records.append(record)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Written: {OUT_PATH}")
    print(f"Records: {len(records)}")

    # Print domain breakdown
    from collections import Counter
    counts = Counter(r["domain"] for r in records)
    for domain, count in sorted(counts.items()):
        print(f"  {domain}: {count}")


if __name__ == "__main__":
    convert()
