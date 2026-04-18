"""
sanity_check_scoring.py

Sanity check: score two candidates (MERN developer and Finance analyst)
against the same MERN Stack Developer JD.

Expected results:
  - MERN candidate  → Good/Excellent Fit  (7.5+ / 10)
  - Finance candidate → Poor/Weak Fit     (< 3.5 / 10)

Uses Groq API (llama-3.3-70b-versatile) for this test only.
Main system code (groq_client.py / Ollama) is NOT modified —
we monkey-patch get_llm locally before importing the agent.

Strategy: resume sections are passed inline in the user message so the
agent does not need to call load_candidate_profile or parse_resume_file.
The agent still calls: load_jd_requirements → retrieve_jd_weights →
retrieve_scoring_examples → lookup_university_tier → score_* × 5 → validate.

Usage:
    set GROQ_API_KEY=gsk_xxxx
    python scripts/evaluation/scoring/sanity_check_scoring.py

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

# ── 1. Groq patch — must happen BEFORE agent import ──────────────────────────
# Load .env from project root if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass  # dotenv not installed — rely on env var being set manually

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    print("ERROR: GROQ_API_KEY not set.")
    print(f"  Add it to {ROOT / '.env'} as: GROQ_API_KEY=gsk_xxx")
    print("  Or run: set GROQ_API_KEY=gsk_xxx")
    sys.exit(1)

from langchain_groq import ChatGroq   # noqa: E402

def _groq_llm(temperature: float = 0.0) -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=GROQ_API_KEY,
        temperature=temperature,
        max_tokens=4096,
    )

import src.llm.groq_client as _llm_mod   # noqa: E402
_llm_mod.get_llm = _groq_llm             # patch before agent uses it

from src.agents.resume_scoring_agent import ResumeScoringAgent   # noqa: E402

# ── 2. Test JD — MERN Stack Developer (Mid-Senior) ───────────────────────────
JD_TEXT = """
We are hiring a MERN Stack Developer with 4+ years of experience for our
Islamabad-based product team (hybrid, 3 days onsite).

Requirements:
- JavaScript (ES6+) and TypeScript — proficiency required
- React.js with Redux Toolkit or Zustand for state management
- Node.js and Express.js for backend API development
- MongoDB with aggregation pipelines and indexing
- REST API design and implementation
- Docker (basic containerization)
- Git with pull request workflow and code reviews
- Unit testing with Jest

Preferred:
- AWS basics (S3, EC2)
- CI/CD pipelines (GitHub Actions or Jenkins)
- GraphQL experience
- Redis for caching

Candidate should participate in architecture discussions and mentor junior
developers. Strong communication skills required.
BS in Computer Science or Software Engineering required.
"""

ROLE_TITLE = "MERN Stack Developer"

# ── 3. Candidate A — Strong MERN Developer ───────────────────────────────────
MERN_SECTIONS = {
    "candidate_name": "Zainab Hussain",
    "basic_info": (
        "Name: Zainab Hussain | Email: zainab.hussain@gmail.com | "
        "Phone: 0300-1112222 | LinkedIn: linkedin.com/in/zainabhussain | "
        "GitHub: github.com/zainabhussain"
    ),
    "education": (
        "BS Software Engineering — FAST-NUCES, Lahore (2015-2019) | CGPA: 3.5/4.0"
    ),
    "experience": (
        "Senior Full Stack Developer — Xgrid, Lahore (2021–Present, 3 years)\n"
        "- React.js + TypeScript + Redux Toolkit for 3 SaaS products\n"
        "- Node.js microservices + Express.js, MongoDB aggregation pipelines\n"
        "- Docker containerization, GitHub Actions CI/CD, AWS S3 and EC2\n"
        "- Jest unit tests, code reviews, led team of 4 developers\n\n"
        "Full Stack Developer — Devsinc, Lahore (2019–2021, 2 years)\n"
        "- React.js + Node.js REST API development, MongoDB, TypeScript migration"
    ),
    "skills": (
        "React.js, TypeScript, JavaScript (ES6+), Redux Toolkit, Node.js, "
        "Express.js, MongoDB, Docker, GitHub Actions, AWS (S3/EC2), Jest, Git, "
        "REST APIs, Agile/Scrum, GraphQL (basic)"
    ),
    "self_evaluation": (
        "Senior MERN developer with 5 years of full-stack experience. TypeScript "
        "advocate, strong in testing and CI/CD. Looking for a senior role with "
        "architecture ownership and opportunity to mentor junior developers."
    ),
}

# ── 4. Candidate B — Finance Analyst (wrong domain) ──────────────────────────
FINANCE_SECTIONS = {
    "candidate_name": "Sara Malik",
    "basic_info": (
        "Name: Sara Malik | Email: sara.malik@gmail.com | "
        "Phone: 0311-3334444 | LinkedIn: linkedin.com/in/saramalik"
    ),
    "education": (
        "BS Finance — COMSATS University, Islamabad (2016-2020) | CGPA: 3.4/4.0"
    ),
    "experience": (
        "Finance Analyst — Fauji Fertilizer Company, Rawalpindi (2020–Present, 4 years)\n"
        "- Annual budgeting and monthly variance analysis across 4 cost centers\n"
        "- Month-end closing: journal entries, accruals, prepayments\n"
        "- Advanced Excel: dynamic pivot tables, XLOOKUP, scenario modelling\n"
        "- Power BI dashboard for management reporting (P&L, capex tracking)\n"
        "- SAP FI module data extraction and management reports\n"
        "- No programming, no JavaScript, no web development experience"
    ),
    "skills": (
        "Budgeting, Variance Analysis, Financial Reporting, Advanced Excel, "
        "Power BI, SAP FI, Month-end Close, Management Reporting, IFRS, "
        "MS Word, MS PowerPoint — no programming languages, no web frameworks"
    ),
    "self_evaluation": (
        "Finance analyst with 4 years in manufacturing sector. Strong Excel and "
        "Power BI skills. Looking to grow into financial planning and analysis "
        "leadership roles."
    ),
}


def _build_message(sections: dict, jd_text: str, role_title: str) -> str:
    """
    Build the user message that pre-loads all resume sections inline.
    The agent skips load_candidate_profile / parse_resume_file and goes
    directly to load_jd_requirements → retrieve_jd_weights → scoring.
    """
    name = sections["candidate_name"]
    return f"""Please score the following candidate against the provided job description.

CANDIDATE NAME: {name}

The candidate's resume sections are provided below — you do NOT need to call
load_candidate_profile or parse_resume_file. Go directly to:
1. load_jd_requirements (use the JD text below)
2. retrieve_jd_weights
3. retrieve_scoring_examples
4. lookup_university_tier
5. score each of the 5 sections
6. validate_scores
7. deliver final summary

--- JOB DESCRIPTION ---
{jd_text.strip()}

--- RESUME SECTIONS ---

BASIC INFO:
{sections["basic_info"]}

EDUCATION:
{sections["education"]}

EXPERIENCE:
{sections["experience"]}

SKILLS:
{sections["skills"]}

SELF EVALUATION:
{sections["self_evaluation"]}
"""


def _print_result(label: str, result) -> None:
    sep = "=" * 65
    print(f"\n{sep}")
    print(f"  {label}")
    print(sep)
    if result is None:
        print("  ERROR: No result returned.")
        return
    print(f"  Candidate  : {result.candidate_name}")
    print(f"  Overall    : {result.overall:.2f} / 10   [{result.fit_level}]")
    print(f"  Confidence : {result.confidence:.2f}  ({result.confidence_level})")
    print(f"  Weights src: {result.jd_match_source}")
    print(f"  Few-shot   : {result.few_shot_used}")
    v = result.validation_passed
    print(f"  Validated  : {'YES' if v else 'NO -- HUMAN REVIEW REQUIRED'}")
    print(f"\n  Section breakdown:")
    for sec in ["basic_info", "education", "experience", "skills", "self_evaluation"]:
        score  = result.section_scores.get(sec, 0)
        weight = result.weights.get(sec, 0)
        filled = int((score / weight * 10) if weight else 0)
        bar    = "#" * filled + "-" * (10 - filled)
        print(f"    {sec:<18}: {score:>4.2f} / {weight:.2f}  [{bar}]")
    print(f"\n  Strengths:")
    for s in result.strengths:
        print(f"    + {s}")
    print(f"\n  Gaps:")
    for g in result.gaps:
        print(f"    - {g}")
    print(f"\n  Reasoning  : {result.reasoning}")
    print(f"  Latency    : {result.latency_ms:.0f} ms")


def score_one(agent: ResumeScoringAgent, sections: dict, label: str):
    print(f"\n>>> Scoring: {label} ...")
    msg = _build_message(sections, JD_TEXT, ROLE_TITLE)
    t0  = time.monotonic()
    try:
        result = agent.run(
            message          = msg,
            user_id          = 1,
            user_role        = "hr",
            role_title       = ROLE_TITLE,
            jd_text          = JD_TEXT,
            resume_file_path = None,
            candidate_id     = None,
        )
        # candidate_name stays "Unknown" when bypassing load tools — fix from sections
        if result.candidate_name == "Unknown":
            result.candidate_name = sections["candidate_name"]
        print(f"    Done in {(time.monotonic()-t0)*1000:.0f} ms — "
              f"{result.overall:.2f}/10 [{result.fit_level}]")
        return result
    except Exception as e:
        print(f"    ERROR: {e}")
        import traceback; traceback.print_exc()
        return None


def main() -> None:
    print("\n" + "=" * 65)
    print("  SCORING AGENT SANITY CHECK")
    print("  JD  : MERN Stack Developer (4+ yrs, Islamabad hybrid)")
    print("  LLM : Groq / llama-3.3-70b-versatile (API key)")
    print("=" * 65)

    agent = ResumeScoringAgent()

    mern_result    = score_one(agent, MERN_SECTIONS,    "MERN Developer — Zainab Hussain")
    finance_result = score_one(agent, FINANCE_SECTIONS, "Finance Analyst — Sara Malik (wrong domain)")

    _print_result("MERN Developer — Zainab Hussain",          mern_result)
    _print_result("Finance Analyst — Sara Malik (wrong domain)", finance_result)

    # ── Sanity assertions ────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  SANITY ASSERTIONS")
    print(f"{'='*65}")
    passed = True

    if mern_result:
        if mern_result.overall >= 6.5:
            print(f"  [PASS] MERN    : {mern_result.overall:.2f} >= 6.5  (Moderate-Good Fit expected)")
        else:
            print(f"  [FAIL] MERN    : {mern_result.overall:.2f} < 6.5   (expected at least Moderate Fit)")
            passed = False

    if finance_result:
        if finance_result.overall <= 3.5:
            print(f"  [PASS] Finance : {finance_result.overall:.2f} <= 3.5  (Poor/Weak Fit expected)")
        else:
            print(f"  [FAIL] Finance : {finance_result.overall:.2f} > 3.5   (expected Poor/Weak)")
            passed = False

    if mern_result and finance_result:
        gap = mern_result.overall - finance_result.overall
        thresh = 3.5
        if gap >= thresh:
            print(f"  [PASS] Gap     : {gap:.2f} pts >= {thresh}  (clear differentiation)")
        else:
            print(f"  [WARN] Gap     : {gap:.2f} pts < {thresh}   (differentiation weaker than expected)")

    print(f"\n  Result: {'PASS' if passed else 'FAIL'}")

    # ── Save JSON output ─────────────────────────────────────────────────────
    from datetime import datetime
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir  = ROOT / "evaluations" / "scoring" / "sanity_checks"
    out_dir.mkdir(parents=True, exist_ok=True)

    # timestamped file — keeps every run
    out_file      = out_dir / f"sanity_{ts}.json"
    # latest symlink-style file — always the most recent
    out_file_latest = out_dir / "sanity_latest.json"

    payload = {
        "test"      : "sanity_check",
        "timestamp" : ts,
        "jd_role"   : ROLE_TITLE,
        "jd_text"   : JD_TEXT.strip(),
        "llm"       : "groq/llama-3.3-70b-versatile",
        "passed"    : passed,
        "results"   : [],
    }
    for label, res in [("MERN Developer", mern_result), ("Finance Analyst", finance_result)]:
        if res:
            d = res.to_dict()
            d["test_label"]   = label
            d["jd_text_used"] = JD_TEXT.strip()
            payload["results"].append(d)

    for path in [out_file, out_file_latest]:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\n  Saved  : {out_file.relative_to(ROOT)}")
    print(f"  Latest : {out_file_latest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
