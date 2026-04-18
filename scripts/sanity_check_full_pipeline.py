"""
sanity_check_full_pipeline.py

End-to-end sanity check using Groq API directly (does not touch groq_client.py).
  1. Run WeightAssignAgent on a sample JD -> show retrieved few-shots + weights
  2. Run ResumeScoringAgent on same JD + a real resume PDF -> show retrieved few-shots + scores

Usage:
    python scripts/sanity_check_full_pipeline.py

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── patch get_llm to use Groq before any agent imports ───────────────────────
from dotenv import load_dotenv
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

if not GROQ_API_KEY:
    print("ERROR: GROQ_API_KEY not found in .env")
    sys.exit(1)

from langchain_groq import ChatGroq

import src.llm.groq_client as _groq_mod
import src.llm as _llm_mod

def _groq_get_llm(temperature: float = 0.0) -> ChatGroq:
    return ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=temperature)

def _groq_ping() -> bool:
    try:
        from langchain_core.messages import HumanMessage
        resp = _groq_get_llm().invoke([HumanMessage(content="Reply with the single word: ready")])
        print(f"  Groq ping OK: {resp.content.strip()!r}")
        return True
    except Exception as exc:
        print(f"  Groq ping FAILED: {exc}")
        return False

# Monkey-patch both modules so ALL agents use Groq for this script only
_groq_mod.get_llm  = _groq_get_llm
_groq_mod.ping_llm = _groq_ping
_llm_mod.get_llm   = _groq_get_llm

# Now safe to import agents
from src.agents.weight_assign_agent import WeightAssignAgent
from src.agents.resume_scoring_agent import ResumeScoringAgent

# ── sample inputs ─────────────────────────────────────────────────────────────

SAMPLE_JD = """
We are looking for a Senior Python Developer with 5+ years of hands-on experience.

Requirements:
- Proficiency in Python 3.x, Django or FastAPI
- RESTful API design and implementation
- PostgreSQL and Redis
- Celery for async task queuing
- Docker and basic DevOps (CI/CD pipelines)
- Strong understanding of OOP and design patterns
- Experience with unit testing (pytest)

Preferred:
- AWS or GCP cloud experience
- Microservices architecture
- Prior team lead or mentoring experience

Role: Senior Python Developer
Location: Islamabad (on-site)
Experience required: 5+ years
Education: BS CS/SE or equivalent
""".strip()

RESUME_PDF = ROOT / "data/datasets/resumes/it/python it/Ali Haider-Pyhton Developer.pdf"


def div(title: str) -> None:
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def main() -> None:

    print(f"\nGroq model : {GROQ_MODEL}")
    print(f"Resume     : {RESUME_PDF.name}")

    # ── STEP 1: Weight Assignment ──────────────────────────────────────────────
    div("STEP 1 -- Weight Assignment")

    weight_agent = WeightAssignAgent()
    w_result = weight_agent.run(SAMPLE_JD)

    print(f"\nFew-shots retrieved : {w_result.few_shots_used}")
    if w_result.few_shot_ids:
        print(f"IDs used            : {w_result.few_shot_ids}")
    else:
        print("(no few-shots retrieved)")

    w = w_result.weights
    weights_dict = {
        "basic_info":      w.basic_info,
        "skills":          w.skills,
        "experience":      w.experience,
        "education":       w.education,
        "self_evaluation": w.self_evaluation,
    }
    total = sum(weights_dict.values())

    print(f"\nAssigned Weights:")
    print(f"  {'Section':<20} {'Weight':>7}")
    print(f"  {'-'*28}")
    for sec, val in weights_dict.items():
        print(f"  {sec.replace('_',' ').title():<20} {val:>7.2f}")
    print(f"  {'-'*28}")
    print(f"  {'TOTAL':<20} {total:>7.2f}")
    print(f"\n  Confidence : {w_result.confidence_level} ({w_result.confidence:.3f})")
    print(f"  Normalized : {w_result.normalized}")

    # ── STEP 2: Resume Scoring ────────────────────────────────────────────────
    div("STEP 2 -- Resume Scoring")

    if not RESUME_PDF.exists():
        print(f"ERROR: Resume PDF not found: {RESUME_PDF}")
        sys.exit(1)

    score_agent = ResumeScoringAgent()
    s_result = score_agent.run(
        message="Score this resume against the provided JD.",
        user_id=1,
        user_role="HR",
        resume_file_path=str(RESUME_PDF),
        jd_text=SAMPLE_JD,
        pre_computed_weights=weights_dict,   # use weights from Step 1 directly
    )

    print(f"\nCandidate      : {s_result.candidate_name}")
    print(f"Few-shot used  : {s_result.few_shot_used}")
    print(f"JD match source: {s_result.jd_match_source}")

    scores = s_result.section_scores
    print(f"\nSection Scores vs Weights:")
    print(f"  {'Section':<20} {'Score':>7}  {'Weight':>7}  {'Ratio':>7}")
    print(f"  {'-'*46}")
    for sec in ["basic_info", "skills", "experience", "education", "self_evaluation"]:
        score  = scores.get(sec, 0.0)
        weight = weights_dict.get(sec, 0.0)
        ratio  = score / weight if weight > 0 else 0.0
        print(f"  {sec.replace('_',' ').title():<20} {score:>7.2f}  {weight:>7.2f}  {ratio:>7.0%}")
    print(f"  {'-'*46}")
    print(f"  {'OVERALL':<20} {s_result.overall:>7.2f}  {total:>7.2f}")

    print(f"\n  Fit Level  : {s_result.fit_level}")
    print(f"  Confidence : {s_result.confidence_level} ({s_result.confidence:.3f})")
    print(f"  University : {s_result.university_tier} tier")
    print(f"  Latency    : {s_result.latency_ms:.0f}ms")
    print(f"  DB id      : {s_result.db_id}")

    if s_result.strengths:
        print(f"\n  Strengths:")
        for s in s_result.strengths:
            print(f"    + {s}")

    if s_result.gaps:
        print(f"\n  Gaps:")
        for g in s_result.gaps:
            print(f"    - {g}")

    div("REASONING (first 1000 chars)")
    print(s_result.reasoning[:1000])
    print("...")

    div("SANITY CHECK COMPLETE")


if __name__ == "__main__":
    main()
