"""
Build input.jsonl entries for real_ and cross_ scoring GT records.
Reads extracted resume JSONs + JD texts from weight_assignment GT,
formats them into the same schema as existing cal_ input entries.
Appends only missing IDs to data/ground_truth/scoring/input.jsonl
"""
import json, glob, sys
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR))

INPUT_FILE   = BASE_DIR / "data" / "ground_truth" / "scoring" / "input.jsonl"
SCORING_GT   = BASE_DIR / "data" / "ground_truth" / "scoring" / "test.jsonl"
EXTRACT_ROOT = BASE_DIR / "data" / "extracted_resumes"
JD_FILE      = BASE_DIR / "data" / "ground_truth" / "weight_assignment" / "test.jsonl"

# ── load existing input IDs ──────────────────────────────────────────────────
existing_ids = set()
if INPUT_FILE.exists():
    for line in open(INPUT_FILE, encoding="utf-8"):
        line = line.strip()
        if line:
            existing_ids.add(json.loads(line)["id"])
print(f"Existing input.jsonl entries: {len(existing_ids)}")

# ── load JDs indexed by role_title ──────────────────────────────────────────
jd_by_role: dict[str, dict] = {}
for line in open(JD_FILE, encoding="utf-8"):
    line = line.strip()
    if line:
        r = json.loads(line)
        jd_by_role[r["role_title"].strip().lower()] = r

# ── load extracted resumes indexed by name ───────────────────────────────────
resume_by_name: dict[str, dict] = {}
for f in glob.glob(str(EXTRACT_ROOT / "**" / "*.json"), recursive=True):
    if "tmp" in f:
        continue
    try:
        d = json.load(open(f, encoding="utf-8", errors="replace"))
        bi = d.get("sections", {}).get("basic_info", {}) or {}
        name = (bi.get("name") or "").strip()
        if name:
            resume_by_name[name.lower()] = d
    except Exception:
        continue
print(f"Extracted resumes indexed: {len(resume_by_name)}")


def sections_to_text(sections: dict) -> str:
    """Convert extracted resume sections dict to plain text."""
    parts = []
    bi = sections.get("basic_info") or {}
    if bi:
        name  = bi.get("name", "")
        email = bi.get("email", "")
        phone = bi.get("phone", "")
        links = " | ".join(filter(None, [bi.get("linkedin",""), bi.get("github","")]))
        header = name
        if email or phone:
            header += f"\n{' | '.join(filter(None,[email,phone,links]))}"
        parts.append(header)

    edu = sections.get("education") or {}
    if edu:
        parts.append("\nEDUCATION")
        if isinstance(edu, dict):
            for deg in (edu.get("degrees") or []):
                title = deg.get("title","")
                field = deg.get("field","")
                inst  = deg.get("institution","")
                year  = deg.get("year","")
                gpa   = deg.get("gpa","")
                line  = f"  {title} {field} — {inst}"
                if year: line += f" ({year})"
                if gpa:  line += f" | GPA: {gpa}"
                parts.append(line)
        elif isinstance(edu, list):
            for e in edu:
                parts.append(f"  {e}")

    exp = sections.get("experience") or {}
    if exp:
        parts.append("\nEXPERIENCE")
        if isinstance(exp, dict):
            for job in (exp.get("jobs") or []):
                title   = job.get("title","")
                company = job.get("company","")
                period  = job.get("period","")
                parts.append(f"  {title} — {company} ({period})")
                for b in (job.get("bullets") or [])[:4]:
                    parts.append(f"    - {b}")
        elif isinstance(exp, list):
            for e in exp:
                parts.append(f"  {e}")

    sk = sections.get("skills") or {}
    if sk:
        parts.append("\nSKILLS")
        if isinstance(sk, dict):
            for cat, items in sk.items():
                if items:
                    vals = ", ".join(items) if isinstance(items, list) else str(items)
                    parts.append(f"  {cat}: {vals}")
        elif isinstance(sk, list):
            parts.append("  " + ", ".join(sk))

    se = sections.get("self_evaluation") or {}
    if se:
        parts.append("\nSELF EVALUATION")
        if isinstance(se, dict):
            text = se.get("text") or se.get("summary") or ""
            if text:
                parts.append(f"  {text[:400]}")
        elif isinstance(se, str):
            parts.append(f"  {se[:400]}")

    return "\n".join(parts)


# ── collect new GT records that need input entries ────────────────────────────
new_entries = []
missing_jd = []
missing_resume = []

for line in open(SCORING_GT, encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    rec = json.loads(line)
    rid = rec.get("id", "")
    if not (rid.startswith("real_") or rid.startswith("cross_")):
        continue
    if rid in existing_ids:
        continue

    cand_name = rec.get("candidate_name", "").strip()
    jd_role   = rec.get("jd_role", "").strip()
    domain    = rec.get("domain", "")
    weights   = rec.get("weights", {})

    # Find JD text
    jd_rec = jd_by_role.get(jd_role.lower())
    if not jd_rec:
        missing_jd.append((rid, jd_role))
        continue

    # Find resume
    resume_data = resume_by_name.get(cand_name.lower())
    if not resume_data:
        missing_resume.append((rid, cand_name))
        continue

    resume_text = sections_to_text(resume_data.get("sections", {}))
    jd_text     = jd_rec.get("jd_text", "")

    new_entries.append({
        "id":          rid,
        "domain":      domain,
        "role_title":  jd_role,
        "weights":     weights,
        "jd_text":     jd_text,
        "resume_text": resume_text,
    })

print(f"New entries to add : {len(new_entries)}")
if missing_jd:
    print(f"Missing JD texts   : {len(missing_jd)}")
    for rid, role in missing_jd:
        print(f"  {rid}: '{role}'")
if missing_resume:
    print(f"Missing resumes    : {len(missing_resume)}")
    for rid, name in missing_resume:
        print(f"  {rid}: '{name}'")

if new_entries:
    with open(INPUT_FILE, "a", encoding="utf-8") as f:
        for entry in new_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"\n[OK] Appended {len(new_entries)} entries -> Total: {len(existing_ids)+len(new_entries)}")
else:
    print("Nothing to append.")
