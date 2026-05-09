"""
Auto-annotate new ground-truth records from raw PDFs using LLM.
Appends to data/ground_truth/resume_extraction/ground_truth.jsonl
"""
import json, os, sys, re, time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR))
GT_JSONL = BASE_DIR / "data" / "ground_truth" / "resume_extraction" / "ground_truth.jsonl"

def _discover_new_resumes(n_per_domain: int = 4) -> list[dict]:
    """Dynamically discover resumes not yet in GT, picking n_per_domain from each domain."""
    import glob
    from collections import defaultdict
    gt_existing = set()
    if GT_JSONL.exists():
        for line in GT_JSONL.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                gt_existing.add(json.loads(line)["file_name"])

    by_domain: dict[str, list] = defaultdict(list)
    for f in sorted(glob.glob(str(BASE_DIR / "data" / "datasets" / "resumes" / "**" / "*.pdf"), recursive=True)):
        parts = Path(f).parts
        if len(parts) < 4:
            continue
        domain = parts[-3]   # e.g. "Finance CVs"
        role   = parts[-2]   # e.g. "Assistant manager finance"
        name   = parts[-1]
        if name not in gt_existing:
            by_domain[domain].append({"domain": domain, "role": role,
                                      "file_name": name, "file_path": str(Path(f).resolve())})

    selected = []
    for domain in ["Finance CVs", "HR CVs", "it"]:
        for rec in by_domain.get(domain, [])[:n_per_domain]:
            selected.append(rec)
    return selected


NEW_RESUMES = _discover_new_resumes(4)

GT_PROMPT = """You are a precise resume annotation expert. Given the raw text of a resume, extract a structured ground-truth JSON.

Return ONLY valid JSON, no commentary. Use null for missing fields.

Schema:
{{
  "basic_info": {{
    "name": "Full Name or null",
    "email": "email or null",
    "phone": "digits only, no spaces/dashes, or null",
    "location": "city or null",
    "linkedin": "linkedin URL or null",
    "github": "github URL or null",
    "portfolio": []
  }},
  "education": {{
    "degrees": [
      {{"title": "degree abbreviation e.g. BS/MBA/BCS", "field": "field of study", "institution": "university name", "end_year": 2020, "grade": "grade string or null"}}
    ],
    "certifications": ["certification name — issuing body"],
    "courses": [],
    "publications": []
  }},
  "experience": {{
    "jobs": [
      {{"title": "job title", "company": "company name", "start": "MM-YYYY or null", "end": "MM-YYYY or null (null if current)", "type": "full-time or part-time or contract or internship"}}
    ],
    "projects": []
  }},
  "skills": {{
    "technical": ["domain skills like Accounting, Python, Machine Learning"],
    "tools": ["software tools like Excel, AutoCAD, JIRA"],
    "soft": ["soft skills like Leadership, Communication"],
    "languages": ["spoken languages like English, Urdu"]
  }},
  "self_evaluation": {{
    "heading_found": false,
    "text": null
  }},
  "metadata": {{
    "completeness": null,
    "flags": [],
    "expected_flags": []
  }}
}}

Rules:
- phone: digits only (remove +92 prefix → replace with 0, no spaces/dashes)
- degrees: use standard abbreviations (BS, MS, MBA, BCS, BE, MCS, etc.)
- jobs: most recent first; end=null means still working there
- skills.technical: domain/hard skills (NOT software tools)
- skills.tools: software applications, frameworks, platforms
- skills.soft: interpersonal/behavioural skills
- certifications: include issuing body if mentioned

RESUME TEXT:
{text}"""


def parse_pdf(file_path: str) -> str:
    try:
        import pdfplumber
        with pdfplumber.open(file_path) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages)[:8000]
    except Exception:
        pass
    try:
        import PyPDF2
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            return "\n".join(page.extract_text() or "" for page in reader.pages)[:8000]
    except Exception as e:
        return f"ERROR: {e}"


def annotate_with_llm(text: str) -> dict:
    from src.llm.groq_client import get_llm
    llm = get_llm(temperature=0.0)
    prompt = GT_PROMPT.format(text=text)
    result = llm.invoke(prompt).content

    # Extract JSON block
    m = re.search(r'\{[\s\S]+\}', result)
    if m:
        return json.loads(m.group())
    return json.loads(result)


def main():
    # Load existing GT to get max id
    existing = []
    if GT_JSONL.exists():
        for line in GT_JSONL.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                existing.append(json.loads(line))

    existing_names = {r["file_name"] for r in existing}
    next_id = max((r["id"] for r in existing), default=0) + 1

    new_records = []
    for meta in NEW_RESUMES:
        if meta["file_name"] in existing_names:
            print(f"  SKIP (already in GT): {meta['file_name']}")
            continue

        if not Path(meta["file_path"]).exists():
            print(f"  SKIP (file not found): {meta['file_name']}")
            continue

        print(f"  Annotating [{next_id}]: {meta['file_name']} ...", end=" ", flush=True)
        text = parse_pdf(meta["file_path"])
        if text.startswith("ERROR"):
            print(f"PDF parse error: {text}")
            continue

        try:
            extracted = annotate_with_llm(text)
        except Exception as e:
            print(f"LLM error: {e}")
            continue

        record = {
            "id":        next_id,
            "file_name": meta["file_name"],
            "domain":    meta["domain"],
            "role":      meta["role"],
            "file_path": meta["file_path"],
            **extracted,
        }
        new_records.append(record)
        print("OK")
        next_id += 1
        time.sleep(1)  # rate limit

    if new_records:
        with open(GT_JSONL, "a", encoding="utf-8") as f:
            for r in new_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\nAppended {len(new_records)} new GT records. Total: {len(existing) + len(new_records)}")
    else:
        print("No new records added.")


if __name__ == "__main__":
    main()
