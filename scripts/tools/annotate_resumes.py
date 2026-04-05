"""
Resume Ground Truth Annotation Tool

Interactive CLI that walks the annotator through one resume at a time,
printing the extracted PDF text so they never need to open the file,
and saving structured JSON ground truth for evaluation.

Reference card: docs/resume_annotation_guide.md  ← keep this open!

Usage:
    python scripts/tools/annotate_resumes.py               # start / resume session
    python scripts/tools/annotate_resumes.py --list        # show remaining resumes
    python scripts/tools/annotate_resumes.py --resume N    # jump to resume N

Output:
    data/ground_truth/resume_extraction/annotated/<id>_<name>.json
    data/ground_truth/resume_extraction/session_state.json

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR   = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from src.utils.document_parser import extract_text_from_file

GT_DIR       = BASE_DIR / "data" / "ground_truth" / "resume_extraction"
ANNOTATED    = GT_DIR / "annotated"
SESSION_FILE = GT_DIR / "session_state.json"
RESUME_LIST  = GT_DIR / "resume_list.json"

# ── colour helpers (work on most terminals) ────────────────────────────────────
def _c(text, code): return f"\033[{code}m{text}\033[0m"
def bold(t):   return _c(t, "1")
def cyan(t):   return _c(t, "36")
def green(t):  return _c(t, "32")
def yellow(t): return _c(t, "33")
def red(t):    return _c(t, "31")
def dim(t):    return _c(t, "2")


# ── auto-detect helpers ────────────────────────────────────────────────────────

def _detect_email(text: str) -> str:
    m = re.search(r"[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}", text)
    return m.group(0) if m else ""

def _detect_phone(text: str) -> str:
    # Pakistani formats: 03xx-xxxxxxx, +923xx, 923xx, bare 10-digit
    m = re.search(
        r"(?:\+92|0092|0)?[-.\s]?3\d{2}[-.\s]?\d{7}"
        r"|(?:\+\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{4}",
        text,
    )
    return m.group(0).strip() if m else ""

def _detect_linkedin(text: str) -> str:
    m = re.search(r"linkedin\.com/in/[\w-]+", text, re.IGNORECASE)
    return m.group(0) if m else ""

def _detect_github(text: str) -> str:
    m = re.search(r"github\.com/[\w-]+", text, re.IGNORECASE)
    return m.group(0) if m else ""


# ── I/O helpers ───────────────────────────────────────────────────────────────

def ask(prompt: str, default: str = "") -> str:
    """Prompt with an optional pre-filled default. Enter accepts default."""
    display_default = f" [{default}]" if default else " []"
    try:
        val = input(f"  {prompt}{display_default} > ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n\nSession paused. Run again to continue.")
        sys.exit(0)
    return val if val else default

def ask_yn(prompt: str, default: bool = False) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    try:
        val = input(f"  {prompt} {hint} > ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\n\nSession paused. Run again to continue.")
        sys.exit(0)
    if val in ("y", "yes"):  return True
    if val in ("n", "no"):   return False
    return default

def ask_list(prompt: str, hint: str = "one per line, blank to finish") -> list[str]:
    print(f"  {prompt} ({hint}):")
    items = []
    while True:
        try:
            val = input("    > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nSession paused. Run again to continue.")
            sys.exit(0)
        if not val:
            break
        items.append(val)
    return items

def ask_csv(prompt: str, default: str = "") -> list[str]:
    """Ask for comma-separated values, return as list."""
    display_default = f" [{default}]" if default else " []"
    try:
        raw = input(f"  {prompt}{display_default} > ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n\nSession paused. Run again to continue.")
        sys.exit(0)
    if not raw and default:
        raw = default
    return [x.strip() for x in raw.split(",") if x.strip()] if raw else []

def separator(title: str = "") -> None:
    width = 56
    if title:
        pad = (width - len(title) - 2) // 2
        print(f"\n{cyan('─' * pad + ' ' + title + ' ' + '─' * pad)}")
    else:
        print(f"\n{dim('─' * width)}")


# ── session state ──────────────────────────────────────────────────────────────

def load_session() -> dict:
    if SESSION_FILE.exists():
        return json.loads(SESSION_FILE.read_text(encoding="utf-8"))
    return {"completed": [], "skipped": []}

def save_session(state: dict) -> None:
    SESSION_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")

def load_resume_list() -> list[dict]:
    if not RESUME_LIST.exists():
        print(red("ERROR: Resume list not found."))
        print("Run: python scripts/tools/build_resume_list.py  first.")
        sys.exit(1)
    return json.loads(RESUME_LIST.read_text(encoding="utf-8"))


# ── completeness scorer ────────────────────────────────────────────────────────

def compute_completeness(sections: dict) -> tuple[float, list[str]]:
    bi = sections.get("basic_info", {})
    ed = sections.get("education", {})
    ex = sections.get("experience", {})
    sk = sections.get("skills", {})

    score = 0.0
    present = []
    missing = []

    checks = [
        (bi.get("name"),                            15, "name"),
        (bi.get("email"),                           15, "email"),
        (bi.get("phone"),                           10, "phone"),
        (bi.get("linkedin") or bi.get("portfolio"), 10, "linkedin/portfolio"),
        (ed.get("degrees"),                         20, "degree"),
        (ex.get("jobs") or ex.get("projects"),      20, "job/project"),
        (sk.get("technical"),                       10, "technical skill"),
    ]
    for value, pts, label in checks:
        if value:
            score += pts
            present.append(f"{green('✓')} {label} (+{pts})")
        else:
            missing.append(f"{red('✗')} {label} (0/{pts})")

    return round(score, 1), present + missing


# ── main annotation flow for one resume ───────────────────────────────────────

def annotate_one(entry: dict, index: int, total: int) -> dict:
    """Run the full annotation flow for one resume. Returns GT dict."""
    file_path = Path(entry["file_path"])
    domain    = entry["domain"]
    role      = entry["role"]

    # ── header ────────────────────────────────────────────────────────────────
    os.system("cls" if os.name == "nt" else "clear")
    print(bold(f"\n{'═' * 58}"))
    print(bold(f"  RESUME {index}/{total}  —  {domain} / {role}"))
    print(bold(f"  FILE: {file_path.name}"))
    print(bold(f"{'═' * 58}"))
    print(dim("\n  Reference card: docs/resume_annotation_guide.md\n"))

    # ── open PDF in system viewer (side by side with terminal) ───────────────
    try:
        import subprocess
        if os.name == "nt":
            os.startfile(str(file_path))
        else:
            subprocess.Popen(["xdg-open", str(file_path)])
        print(green(f"  Opened: {file_path.name}"))
        print(dim("  Arrange the PDF window on one side, terminal on the other."))
    except Exception as e:
        print(yellow(f"  Could not auto-open PDF ({e}) — open it manually."))

    # ── extract text ──────────────────────────────────────────────────────────
    try:
        text = extract_text_from_file(file_path)
    except Exception as e:
        print(red(f"  Could not read file: {e}"))
        return None

    input(dim("\n  Press Enter when you have read the PDF and are ready to annotate..."))

    # ── auto-detect ───────────────────────────────────────────────────────────
    auto_email    = _detect_email(text)
    auto_phone    = _detect_phone(text)
    auto_linkedin = _detect_linkedin(text)
    auto_github   = _detect_github(text)

    # Try to detect name from first non-empty line
    first_lines = [l.strip() for l in text.split("\n") if l.strip()][:3]
    auto_name   = first_lines[0] if first_lines else ""

    # ── SECTION 1: basic_info ─────────────────────────────────────────────────
    separator("BASIC INFO")
    print(dim("  Auto-detected values shown in [brackets]. Press Enter to accept."))

    name      = ask("name",      auto_name)
    email     = ask("email",     auto_email)
    phone     = ask("phone",     auto_phone)
    location  = ask("location",  "")
    linkedin  = ask("linkedin",  auto_linkedin)
    github    = ask("github",    auto_github)
    portfolio = ask_csv("portfolio (other URLs, comma-sep)", "")

    basic_info = {
        "name":      name or None,
        "email":     email or None,
        "phone":     phone or None,
        "location":  location or None,
        "linkedin":  linkedin or None,
        "github":    github or None,
        "portfolio": portfolio,
    }

    # ── SECTION 2: education ──────────────────────────────────────────────────
    separator("EDUCATION")
    print(dim("  Degrees, certifications, courses, publications."))
    print(dim("  FYP/Thesis → attach to the degree it belongs to."))

    degrees = []
    deg_num = 1
    while True:
        print(f"\n  {yellow(f'Degree {deg_num}')} (press Enter on degree field to skip):")
        deg_type = ask(f"  degree (e.g. BS, MBA, PhD)", "")
        if not deg_type:
            break
        deg_field   = ask(f"  field (e.g. Computer Science)", "")
        deg_inst    = ask(f"  institution", "")
        deg_year    = ask(f"  year (e.g. 2022 or Expected 2025)", "")
        deg_gpa     = ask(f"  GPA/CGPA (blank if not listed)", "")
        deg_thesis  = ask(f"  FYP/thesis title (blank if none)", "")
        degrees.append({
            "degree":       deg_type,
            "field":        deg_field or None,
            "institution":  deg_inst or None,
            "year":         deg_year or None,
            "gpa":          deg_gpa or None,
            "thesis_title": deg_thesis or None,
        })
        deg_num += 1
        if not ask_yn("  Add another degree?", False):
            break

    print(dim("\n  Certifications — format: Name | Issuer | Year"))
    print(dim("  e.g.:  AWS Solutions Architect | Amazon | 2023"))
    raw_certs = ask_list("  Certifications")
    certifications = []
    for c in raw_certs:
        parts = [p.strip() for p in c.split("|")]
        certifications.append({
            "name":   parts[0] if len(parts) > 0 else c,
            "issuer": parts[1] if len(parts) > 1 else None,
            "year":   parts[2] if len(parts) > 2 else None,
        })

    courses      = ask_list("  Courses / training (one per line)")

    print(dim("\n  Publications — format: Title | Venue | Year"))
    raw_pubs = ask_list("  Publications")
    publications = []
    for p in raw_pubs:
        parts = [x.strip() for x in p.split("|")]
        publications.append({
            "title": parts[0] if len(parts) > 0 else p,
            "venue": parts[1] if len(parts) > 1 else None,
            "year":  parts[2] if len(parts) > 2 else None,
        })

    education = {
        "degrees":        degrees,
        "certifications": certifications,
        "courses":        courses,
        "publications":   publications,
    }

    # ── SECTION 3: experience ─────────────────────────────────────────────────
    separator("EXPERIENCE")
    print(dim("  Jobs (full-time/part-time/internship/volunteer/freelance) + Projects."))
    print(dim("  Volunteer work → type=volunteer. Projects/FYP → projects section."))

    jobs = []
    job_num = 1
    while True:
        print(f"\n  {yellow(f'Job {job_num}')} (press Enter on title to skip):")
        j_title = ask("  title", "")
        if not j_title:
            break
        j_company = ask("  company", "")
        j_start   = ask("  start (YYYY-MM or YYYY)", "")
        j_end     = ask("  end (YYYY-MM, YYYY, or Present)", "")
        j_type    = ask("  type (full-time/part-time/internship/volunteer/freelance)", "full-time")
        print(dim("  Key bullets (2-3 is enough, one per line):"))
        j_bullets = ask_list("  bullets")
        jobs.append({
            "title":   j_title,
            "company": j_company or None,
            "start":   j_start or None,
            "end":     j_end or None,
            "type":    j_type,
            "bullets": j_bullets,
        })
        job_num += 1
        if not ask_yn("  Add another job?", False):
            break

    projects = []
    proj_num = 1
    while True:
        print(f"\n  {yellow(f'Project {proj_num}')} (press Enter on name to skip):")
        p_name = ask("  name", "")
        if not p_name:
            break
        p_tech    = ask_csv("  tech_stack (comma-sep)", "")
        p_desc    = ask("  description", "")
        p_context = ask("  context (academic/personal/professional)", "academic")
        projects.append({
            "name":       p_name,
            "tech_stack": p_tech,
            "description": p_desc or None,
            "context":    p_context,
        })
        proj_num += 1
        if not ask_yn("  Add another project?", False):
            break

    experience = {"jobs": jobs, "projects": projects}

    # ── SECTION 4: skills ─────────────────────────────────────────────────────
    separator("SKILLS")
    print(dim("  technical: Python, SQL, TensorFlow  |  tools: Git, Docker, Jira"))
    print(dim("  soft: only if explicitly listed  |  languages: English, Urdu"))

    technical = ask_csv("  technical skills")
    tools_    = ask_csv("  tools / platforms / software")
    soft      = ask_csv("  soft skills (only if explicitly listed)")
    languages = ask_csv("  spoken languages", "English, Urdu")

    skills = {
        "technical": technical,
        "tools":     tools_,
        "soft":      soft,
        "languages": languages,
    }

    # ── SECTION 5: self_evaluation ────────────────────────────────────────────
    separator("SELF EVALUATION")
    print(dim("  Objective / Summary / Profile / About Me / Career Statement etc."))
    print(dim("  If not present, press Enter on heading to skip."))

    se_heading = ask("  heading found (exact heading from resume)", "")
    se_text    = None
    if se_heading:
        print(dim("  Paste the paragraph (multiple lines OK), then blank line to finish:"))
        lines = []
        while True:
            try:
                ln = input("    > ")
            except (EOFError, KeyboardInterrupt):
                break
            if not ln.strip() and lines:
                break
            lines.append(ln)
        se_text = "\n".join(lines).strip() or None

    self_evaluation = {
        "text":         se_text,
        "heading_found": se_heading or None,
    }

    # ── ANOMALIES ─────────────────────────────────────────────────────────────
    separator("EXPECTED FLAGS / ANOMALIES")
    print(dim("  Note anything suspicious: gaps, date contradictions, skill mismatches."))
    print(dim("  These become ground truth for the agent's anomaly detection."))
    print(dim("  Leave blank if nothing suspicious."))
    expected_flags = ask_list("  Flags (one per line)")

    # ── ANNOTATOR NOTES ───────────────────────────────────────────────────────
    separator("ANNOTATOR NOTES")
    print(dim("  Any ambiguous decisions you made. Researcher will review."))
    notes = ask_list("  Notes (one per line)")

    # ── COMPLETENESS ──────────────────────────────────────────────────────────
    sections_for_score = {
        "basic_info":  basic_info,
        "education":   education,
        "experience":  experience,
        "skills":      skills,
        "self_evaluation": self_evaluation,
    }
    completeness, breakdown = compute_completeness(sections_for_score)

    # ── SUMMARY ───────────────────────────────────────────────────────────────
    separator()
    print(bold(f"  Completeness: {completeness}/100"))
    for line in breakdown:
        print(f"    {line}")

    # ── BUILD GT DICT ─────────────────────────────────────────────────────────
    gt = {
        "metadata": {
            "resume_id":      entry["id"],
            "file_path":      entry["file_path"],
            "domain":         domain,
            "role":           role,
            "annotated_at":   datetime.now().isoformat(timespec="seconds"),
            "completeness":   completeness,
            "expected_flags": expected_flags,
            "annotator_notes": notes,
        },
        "sections": {
            "basic_info":      basic_info,
            "education":       education,
            "experience":      experience,
            "skills":          skills,
            "self_evaluation": self_evaluation,
        },
    }

    return gt


# ── save ground truth ─────────────────────────────────────────────────────────

def save_gt(gt: dict, entry: dict) -> Path:
    ANNOTATED.mkdir(parents=True, exist_ok=True)
    rid    = entry["id"]
    name   = re.sub(r"[^\w\s-]", "", Path(entry["file_path"]).stem)
    name   = re.sub(r"\s+", "_", name.strip())[:40]
    domain = entry["domain"].replace(" ", "_").lower()
    out    = ANNOTATED / f"{rid:03d}_{domain}_{name}.json"
    out.write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Resume ground truth annotation tool")
    parser.add_argument("--list",   action="store_true", help="Show remaining resumes and exit")
    parser.add_argument("--resume", type=int, default=None, help="Jump to resume number N")
    args = parser.parse_args()

    resume_list = load_resume_list()
    session     = load_session()
    completed   = set(session.get("completed", []))
    skipped     = set(session.get("skipped",   []))
    total       = len(resume_list)

    if args.list:
        print(f"\nResume list ({total} total, {len(completed)} done, {len(skipped)} skipped):\n")
        for e in resume_list:
            status = green("done  ") if e["id"] in completed else \
                     yellow("skip  ") if e["id"] in skipped  else \
                     dim("todo  ")
            print(f"  {e['id']:>3}  {status}  {e['domain']:<20}  {e['role']:<30}  {Path(e['file_path']).name}")
        remaining = total - len(completed) - len(skipped)
        print(f"\n  Remaining: {remaining}")
        return

    # Determine starting point
    if args.resume:
        start_id = args.resume
    else:
        # Find first incomplete
        done_and_skip = completed | skipped
        remaining = [e for e in resume_list if e["id"] not in done_and_skip]
        if not remaining:
            print(green("\nAll resumes annotated! Ground truth complete."))
            return
        start_id = remaining[0]["id"]

    # Run annotation loop
    for entry in resume_list:
        if entry["id"] < start_id:
            continue
        if entry["id"] in completed:
            print(dim(f"  Skipping #{entry['id']} (already done)"))
            continue

        position = list(e["id"] for e in resume_list).index(entry["id"]) + 1
        gt = annotate_one(entry, position, total)

        if gt is None:
            print(yellow(f"\n  Resume #{entry['id']} could not be read — marking as skipped."))
            session["skipped"] = list(skipped | {entry["id"]})
            save_session(session)
            continue

        # Save
        out_path = save_gt(gt, entry)
        completed.add(entry["id"])
        session["completed"] = list(completed)
        save_session(session)

        print(green(f"\n  Saved: {out_path.name}"))
        print(f"  Progress: {len(completed)}/{total} done\n")

        # Ask if continue
        remaining_count = total - len(completed) - len(skipped)
        if remaining_count > 0:
            cont = ask_yn(f"  Continue to next resume? ({remaining_count} remaining)", True)
            if not cont:
                print("\nSession paused. Run again to continue.")
                break
        else:
            print(green("\nAll resumes annotated! Ground truth complete."))
            break


if __name__ == "__main__":
    main()
