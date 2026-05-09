"""
Resume Scoring Agent — Tool-Calling Architecture

Scores a candidate's resume against a job description, producing a weighted
section-by-section score that sums to 10.0.

The LLM autonomously decides which tools to call and in what order — this is
the ReAct pattern (Yao et al. 2022) applied to candidate evaluation.

Input Modes
-----------
  Mode A — Resume from DB + role title (no JD provided):
      Slots: candidate_id, role_title
      Agent retrieves weights from ChromaDB using role_title as query.

  Mode B — Resume file + JD text (both provided):
      Slots: resume_file_path, jd_text
      Agent parses resume, extracts JD requirements, retrieves weights.

  Mode C — Batch (N resumes + 1 JD):
      Called via run_batch() — loops Mode B internally.

Scoring Schema (sums to 10.0)
------------------------------
  basic_info     (0.5–1.5)  — contact completeness, professionalism
  education      (1.0–3.0)  — degree match, field relevance, university tier
  experience     (2.0–5.0)  — years, domain relevance, seniority
  skills         (2.0–4.0)  — required + preferred skill overlap
  self_evaluation(0.5–1.5)  — objective/summary alignment

Tool Loop (13 tools)
--------------------
  1.  load_candidate_profile     — fetch extracted JSON from candidates table
  2.  parse_resume_file          — document → text → structured sections
  3.  load_jd_requirements       — LLM extracts requirements from JD text
  4.  retrieve_jd_weights        — ChromaDB: nearest JD weights
  5.  retrieve_scoring_examples  — ChromaDB: past HR-validated scorings (few-shot)
  6.  lookup_university_tier     — JSON tier lookup (NUST tier1, COMSATS tier2...)
  7.  score_basic_info           — contact completeness → score out of weight
  8.  score_education            — degree + field + tier → score out of weight
  9.  score_experience           — years + domain + seniority → score out of weight
  10. score_skills               — exact + fuzzy skill overlap → score out of weight
  11. score_self_evaluation      — objective alignment → score out of weight
  12. validate_scores            — checks all 5 scores against weights, triggers self-correction
  13. store_scoring_feedback     — HR correction → ChromaDB + DB (learning loop)

Confidence Scoring
------------------
  S1 Tool coverage    (0.30): all 4 section scorers + weight retrieval called
  S2 Attempts         (0.25): clean first-pass vs retries
  S3 Context richness (0.25): JD requirements loaded + few-shot examples found
  S4 Learning signal  (0.20): scoring_examples retrieved (not cold start)

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
import re
import time
from difflib import SequenceMatcher
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from src.db.database import DatabaseManager, db as _global_db
from src.llm.groq_client import get_llm
from src.utils.logger import get_logger
from src.vector_store.chroma_manager import ChromaManager

logger = get_logger(__name__)

# ── constants ─────────────────────────────────────────────────────────────────
MAX_TOOL_ITERATIONS = 18   # 13 tools + up to 3 validate_scores correction cycles
TEMPERATURE         = 0.1   # low for consistent scoring

UNIVERSITY_TIERS_PATH = Path(__file__).resolve().parents[2] / "data" / "university_tiers.json"
EXTRACTED_RESUMES_DIR = Path(__file__).resolve().parents[2] / "data" / "extracted_resumes"

# ── confidence scoring ────────────────────────────────────────────────────────
_CONFIDENCE_BANDS = [
    (0.85, "very_high"),
    (0.70, "high"),
    (0.50, "medium"),
    (0.30, "low"),
    (0.00, "very_low"),
]

FIT_BANDS = [
    (8.5, "Excellent Fit"),
    (7.0, "Good Fit"),
    (5.0, "Moderate Fit"),
    (3.0, "Weak Fit"),
    (0.0, "Poor Fit"),
]

# Section weight ranges (from WeightSchema) — used for validation
WEIGHT_RANGES = {
    "basic_info":      (0.5, 1.5),
    "skills":          (2.0, 4.0),
    "experience":      (2.0, 5.0),
    "education":       (1.0, 3.0),
    "self_evaluation": (0.5, 1.5),
}

# Default domain weights when ChromaDB returns nothing
DOMAIN_DEFAULT_WEIGHTS = {
    "finance":          {"basic_info": 1.0, "skills": 2.5, "experience": 4.5, "education": 1.5, "self_evaluation": 0.5},
    "hr":               {"basic_info": 1.0, "skills": 2.5, "experience": 4.0, "education": 2.0, "self_evaluation": 0.5},
    "python":           {"basic_info": 0.5, "skills": 4.0, "experience": 3.5, "education": 1.5, "self_evaluation": 0.5},
    "mern_stack":       {"basic_info": 0.5, "skills": 4.0, "experience": 3.5, "education": 1.5, "self_evaluation": 0.5},
    "computer_vision":  {"basic_info": 0.5, "skills": 3.5, "experience": 3.5, "education": 2.0, "self_evaluation": 0.5},
    "data_science":     {"basic_info": 0.5, "skills": 3.5, "experience": 3.5, "education": 2.0, "self_evaluation": 0.5},
    "general":          {"basic_info": 1.0, "skills": 3.0, "experience": 3.5, "education": 2.0, "self_evaluation": 0.5},
}


def _infer_role_from_jd_text(jd_text: str) -> str:
    """Best-effort role title extraction from raw JD text."""
    if not jd_text:
        return "Unknown Role"
    lines = [ln.strip() for ln in str(jd_text).splitlines() if ln.strip()]
    # Prefer short title-like lines from top of JD.
    for ln in lines[:12]:
        low = ln.lower()
        if len(ln) > 80:
            continue
        if any(k in low for k in ("analyst", "engineer", "developer", "manager", "specialist", "associate", "lead", "officer")):
            return ln
    return lines[0][:80] if lines else "Unknown Role"

_TOOL_INSTRUCTIONS = """
TOOL USAGE PROTOCOL — RESUME SCORING AGENT

You score candidate resumes against job descriptions. Follow this sequence EXACTLY.

════════════════════════════════════════════════════════════════
STEP 1 — LOAD CANDIDATE DATA (choose one based on what was provided)
════════════════════════════════════════════════════════════════
  If candidate_id given:     call load_candidate_profile(candidate_id)
  If resume file given:      call parse_resume_file(file_path)

════════════════════════════════════════════════════════════════
STEP 2 — UNDERSTAND THE JD
════════════════════════════════════════════════════════════════
  call load_jd_requirements(jd_text)
  This extracts: required_degree, min_years, required_skills,
                 preferred_skills, seniority, domain.

════════════════════════════════════════════════════════════════
STEP 3 — GET WEIGHTS
════════════════════════════════════════════════════════════════
  call retrieve_jd_weights(role_title, jd_text)
  Returns weights: {basic_info, skills, experience, education, self_evaluation}
  These sum to 10.0. Each section is scored OUT OF its weight.
  RECORD THESE WEIGHTS — you will need them for every section score.

════════════════════════════════════════════════════════════════
STEP 4 — JD ↔ RESUME MATCH ANALYSIS (MANDATORY before scoring)
════════════════════════════════════════════════════════════════
  Before scoring any section, explicitly compare the JD requirements against
  the resume content. In your reasoning, document:

  a) Skills match:
     - Required skills present in resume: [list them]
     - Required skills MISSING from resume: [list them]
     - Preferred skills present: [list them]

  b) Experience match:
     - JD requires X years. Candidate has Y years. Match: strong/partial/weak.
     - Domain relevance: same domain? adjacent? unrelated?
     - Career gaps noted: yes/no. If yes, note impact.

  c) Education match:
     - JD requires degree. Candidate has: [degree, institution].
     - Degree matches requirement: yes/no/partial.

  d) Overall fit assessment:
     - Based on this analysis, you expect overall score to be in range: [X–Y]/10.
     - This anchors your section scores so they are consistent with the match.

  This analysis is NOT a tool call — it is your internal reasoning step.
  Write it before calling any section scorer.

════════════════════════════════════════════════════════════════
STEP 5 — GET FEW-SHOT CONTEXT
════════════════════════════════════════════════════════════════
  call retrieve_scoring_examples(candidate_summary, jd_role)
  Returns past HR-validated scorings for similar JDs with full reasoning.

  CRITICAL — HOW TO USE EXAMPLES WITH DIFFERENT WEIGHTS:
  Each example shows scores achieved under THAT example's weights.
  Your current weights may be different. You MUST normalise.

  Formula: normalised_ratio = example_score / example_weight
  Apply to your weight: your_score = normalised_ratio × your_weight

  Example:
    Retrieved example: experience score 3.0 out of example weight 5.0
    → ratio = 3.0/5.0 = 0.60  (candidate had 60% of experience requirement)
    Your weight for experience = 4.0
    → your score = 0.60 × 4.0 = 2.4 (if this candidate has similar experience)

  Use this ratio-based thinking to calibrate. If your candidate is stronger
  or weaker than the retrieved example, adjust up or down from the ratio accordingly.

════════════════════════════════════════════════════════════════
STEP 6 — LOOK UP UNIVERSITY TIER (for education scoring)
════════════════════════════════════════════════════════════════
  call lookup_university_tier(institution_name)
  Returns: tier_1, tier_2, tier_3, or unknown.
  Tier 1 = NUST, LUMS, IBA, FAST-NUCES (bonus).
  Tier 3 = unknown/unrecognised (slight penalty).

════════════════════════════════════════════════════════════════
STEP 7 — SCORE EACH SECTION (all 5, in any order)
════════════════════════════════════════════════════════════════
  call score_basic_info(basic_info_data, weight)
  call score_education(education_data, jd_requirements, weight, university_tier)
  call score_experience(experience_data, jd_requirements, weight)
  call score_skills(skills_data, jd_requirements, weight)
  call score_self_evaluation(self_eval_data, jd_requirements, weight)

  RULES:
  - Each score MUST be between 0.0 and its weight (inclusive).
  - Your Step 4 match analysis and Step 5 ratio calibration MUST inform each score.
  - Be strict: score what is explicitly stated. Do not infer missing skills.
  - Partial credit for partial matches (e.g. 3yr when 5yr required → ~60% of weight).
  - A retrieved example scoring 3/5 while your weight is 4 does NOT mean 3/4.
    Use the ratio: 3/5 = 0.60, so your baseline is 0.60 × 4 = 2.4, then adjust
    up/down based on how your candidate compares to the retrieved candidate.

  SKILLS AUGMENTATION (IMPORTANT):
  When calling score_skills, if the dedicated skills section is sparse (< 5 skills listed),
  you MUST supplement it with skills and tools evidenced in the experience bullets.
  Pass as skills_data: the skills section + "Additional skills from experience: [tools/systems/
  methods mentioned in work experience bullets]".
  Also include professional qualifications from education as demonstrated skills
  (e.g. ACCA/ICAP → financial accounting, auditing, IFRS; CFA → investment analysis).

════════════════════════════════════════════════════════════════
STEP 8 — VALIDATE ALL SCORES (MANDATORY)
════════════════════════════════════════════════════════════════
After scoring all 5 sections, call:
  validate_scores(basic_info=X, skills=X, experience=X,
                  education=X, self_evaluation=X)

  Pass each section score as a separate float argument.
  - If VALID → proceed to Step 9.
  - If INVALID → read the error message carefully. Re-call the offending
    section scorer with a corrected value, then call validate_scores again.
  - Repeat until VALID (up to 3 correction attempts).

════════════════════════════════════════════════════════════════
STEP 9 — DELIVER FINAL RESPONSE
════════════════════════════════════════════════════════════════
Only after validate_scores returns VALID, provide a clear summary:
  - Overall score out of 10
  - Fit level (Excellent/Good/Moderate/Weak/Poor)
  - Top 3 strengths (cite specific resume facts)
  - Top 3 gaps (cite specific missing JD requirements)
  - Brief reasoning (2-3 sentences linking match analysis to final score)

ABSOLUTE RULES:
- NEVER skip retrieve_jd_weights — weights are required before scoring.
- NEVER skip the Step 4 match analysis — it anchors all section scores.
- NEVER skip validate_scores — it is the final gate before the summary.
- NEVER score a section above its weight.
- NEVER infer skills or experience not stated in the resume.
- NEVER copy an example's raw score to your record if the weights differ — always normalise.
"""


# ── result dataclass ──────────────────────────────────────────────────────────

@dataclass
class ScoringResult:
    """Structured output from the Resume Scoring Agent."""
    candidate_name:   str
    jd_role:          str
    weights:          dict
    section_scores:   dict
    overall:          float
    fit_level:        str
    strengths:        list[str]
    gaps:             list[str]
    university_tier:  str
    jd_match_source:  str
    few_shot_used:    bool
    retrieved_examples_count: int
    confidence:       float
    confidence_level: str
    reasoning:        str
    latency_ms:       float
    validation_passed: bool = True   # False = scores were mechanically clamped, not LLM-validated
    db_id:            int | None = None
    response:         str = ""

    def to_dict(self) -> dict:
        return {
            "candidate_name":   self.candidate_name,
            "jd_role":          self.jd_role,
            "weights":          self.weights,
            "section_scores":   self.section_scores,
            "overall":          round(self.overall, 2),
            "fit_level":        self.fit_level,
            "strengths":        self.strengths,
            "gaps":             self.gaps,
            "university_tier":  self.university_tier,
            "jd_match_source":  self.jd_match_source,
            "few_shot_used":    self.few_shot_used,
            "retrieved_examples_count": self.retrieved_examples_count,
            "confidence":       round(self.confidence, 4),
            "confidence_level": self.confidence_level,
            "validation_passed": self.validation_passed,
            "reasoning":        self.reasoning,
            "latency_ms":       round(self.latency_ms, 1),
            "db_id":           self.db_id,
        }


# ── helpers ───────────────────────────────────────────────────────────────────

def _fit_level(overall: float) -> str:
    for threshold, label in FIT_BANDS:
        if overall >= threshold:
            return label
    return "Poor Fit"


def _infer_domain_group_from_text(text: str) -> str:
    """Infer broad domain group from free text."""
    t = str(text or "").lower()
    tech_hits = sum(
        1
        for k in (
            "python", "javascript", "react", "node", "django", "flask", "sql",
            "docker", "kubernetes", "devops", "machine learning", "deep learning",
            "data scientist", "software", "developer", "engineer", "api",
        )
        if k in t
    )
    finance_hits = sum(
        1
        for k in (
            "finance", "financial", "account", "accounting", "audit", "ifrs",
            "gaap", "tax", "ledger", "erp", "sap", "quickbooks", "cfa", "acca",
            "icap", "payable", "receivable",
        )
        if k in t
    )
    hr_hits = sum(
        1
        for k in (
            "human resource", "hr ", "recruit", "talent", "employee", "payroll",
            "hris", "ats", "compensation", "onboarding", "workforce", "l&d",
        )
        if k in t
    )
    best = max(tech_hits, finance_hits, hr_hits)
    if best <= 0:
        return "general"
    if best == tech_hits:
        return "tech"
    if best == finance_hits:
        return "finance"
    return "hr"


def _domain_group_from_jd_domain(jd_domain: str) -> str:
    d = (jd_domain or "").lower().strip()
    if d in {"python", "mern_stack", "computer_vision", "data_science", "nlp", "java", "devops", "data_engineering"}:
        return "tech"
    if d == "finance":
        return "finance"
    if d == "hr":
        return "hr"
    return "general"


def _extract_groq_wait_time(error_str: str) -> float:
    m = re.search(r"try again in (\d+)m([\d.]+)s", error_str)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    m = re.search(r"try again in ([\d.]+)s", error_str)
    if m:
        return float(m.group(1))
    return 65.0


def _is_rate_limit(exc: Exception) -> bool:
    s = str(exc).lower()
    return "rate_limit" in s or "429" in s or "rate limit" in s


def _is_tool_format_error(exc: Exception) -> bool:
    s = str(exc).lower()
    return "tool call validation failed" in s or ("400" in s and "tool" in s)


def _load_university_tiers() -> dict:
    """Load university tier data from JSON."""
    try:
        with open(UNIVERSITY_TIERS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"tiers": {}}


def _find_university_tier(institution: str, tier_data: dict) -> tuple[str, float]:
    """Return (tier_key, bonus) for a given institution name."""
    if not institution:
        return "unknown", 0.0
    inst_lower = institution.lower()
    for tier_key, tier_info in tier_data.get("tiers", {}).items():
        if tier_key == "unknown":
            continue
        for uni_name in tier_info.get("universities", []):
            if uni_name.lower() in inst_lower or inst_lower in uni_name.lower():
                return tier_key, tier_info.get("bonus", 0.0)
    return "unknown", 0.0


def _compute_confidence(ctx: dict) -> tuple[float, str]:
    """
    Four-signal confidence score:
      S1 Tool coverage    0.25 — all 5 section scorers + weight retrieval + validate_scores
      S2 Attempts         0.25 — clean first-pass (penalised for retries)
      S3 Context richness 0.25 — JD requirements loaded + candidate profile loaded
      S4 Learning signal  0.25 — scoring_examples retrieved (not cold start)
    """
    tools = set(ctx.get("tools_called", []))

    # S1 — section coverage including validate_scores
    required = {
        "retrieve_jd_weights",
        "score_education", "score_experience",
        "score_skills", "score_self_evaluation",
        "validate_scores",
    }
    coverage = len(tools & required) / len(required)
    s1 = round(0.25 * coverage, 4)

    # S2 — attempts (validate correction cycles count as retries)
    validate_calls   = ctx.get("validate_calls", 0)
    correction_extra = max(0, validate_calls - 1)   # first call is free
    attempts = (
        ctx.get("tool_format_errors", 0)
        + ctx.get("rate_limit_retries", 0)
        + correction_extra
    )
    s2 = 0.25 if attempts == 0 else max(0.05, 0.25 - attempts * 0.05)

    # S3 — context richness
    jd_loaded      = "load_jd_requirements" in tools or ctx.get("jd_requirements_loaded", False)
    profile_loaded = ("load_candidate_profile" in tools or "parse_resume_file" in tools)
    s3 = 0.25 if (jd_loaded and profile_loaded) else (0.12 if profile_loaded else 0.0)

    # S4 — few-shot learning signal
    s4 = 0.25 if ctx.get("few_shot_used", False) else 0.0

    score = round(min(1.0, s1 + s2 + s3 + s4), 4)
    level = "very_low"
    for threshold, label in _CONFIDENCE_BANDS:
        if score >= threshold:
            level = label
            break
    return score, level


# ── tool arg coercion helpers ─────────────────────────────────────────────────

def _coerce_weight(w) -> float:
    """Normalise weight regardless of how the LLM serialised it."""
    if isinstance(w, (int, float)):
        return float(w)
    if isinstance(w, dict):
        for k in ("value", "weight", "val"):
            if k in w:
                try:
                    return float(w[k])
                except (TypeError, ValueError):
                    pass
        try:
            return float(next(iter(w.values())))
        except (StopIteration, TypeError, ValueError):
            pass
    try:
        return float(str(w).replace(",", "."))
    except (TypeError, ValueError):
        return 1.0


def _unpack_bundled(data, jd_req, weight, data_key: str):
    """
    Handle the case where the LLM bundles all args into the first parameter as a dict.
    e.g. score_experience(experience_data={'experience_data': {...}, 'jd_requirements': ..., 'weight': 4.0})
    """
    if isinstance(data, dict) and data_key in data:
        inner = data
        data    = inner.get(data_key, inner)
        jd_req  = inner.get("jd_requirements", jd_req)
        weight  = inner.get("weight", weight)
    if isinstance(data, (dict, list)):
        data = json.dumps(data)
    if isinstance(jd_req, (dict, list)):
        jd_req = json.dumps(jd_req)
    return data, jd_req, weight


# ── agent ─────────────────────────────────────────────────────────────────────

class ResumeScoringAgent:
    """
    Tool-calling resume scoring agent.

    The LLM decides which tools to call and in what order.
    Python enforces scoring rules (section ≤ weight) at the tool level.

    Usage:
        agent = ResumeScoringAgent()

        # Mode A — from DB
        result = agent.run(
            message="Score candidate 3 for a Finance Manager role",
            user_id=6, user_role="HR",
            candidate_id=3, role_title="Finance Manager",
        )

        # Mode B — from file + JD
        result = agent.run(
            message="Score this resume against the attached JD",
            user_id=6, user_role="HR",
            resume_file_path="/path/to/resume.pdf",
            jd_text="We are looking for a...",
        )
    """

    def __init__(self, db_instance: DatabaseManager | None = None) -> None:
        self._db          = db_instance or _global_db
        self._llm         = get_llm(temperature=TEMPERATURE)
        self._chroma      = ChromaManager()
        self._tier_data   = _load_university_tiers()
        logger.info(
            f"ResumeScoringAgent ready — model={self._llm.model_name}"
        )

    # ── public API ────────────────────────────────────────────────────────────

    def run(
        self,
        message: str,
        user_id: int,
        user_role: str,
        candidate_id: int | None = None,
        role_title: str | None = None,
        resume_file_path: str | None = None,
        resume_text: str | None = None,
        jd_text: str | None = None,
        zero_shot: bool = False,
        pre_computed_weights: dict | None = None,
    ) -> ScoringResult:
        # pre_computed_weights: if given, used directly and retrieve_jd_weights tool is excluded
        """
        Score one resume and return a ScoringResult.

        Args:
            zero_shot: If True, skip retrieve_scoring_examples (ablation mode).
                       Used by evaluation to compare few-shot vs zero-shot performance.
        """
        start_ms = time.monotonic() * 1000

        _ctx: dict[str, Any] = {
            "tools_called":           [],
            "tool_format_errors":     0,
            "rate_limit_retries":     0,
            "validate_calls":         0,
            "validation_passed":      False,   # set True only when validate_scores returns VALID
            "jd_requirements_loaded": False,
            "few_shot_used":          False,
            "retrieved_examples_count": 0,
            "weights":                dict(pre_computed_weights) if pre_computed_weights else {},
            "jd_match_source":        "pre_computed" if pre_computed_weights else "domain_default",
            "pre_parsed_text":        resume_text or "",
            "university_tier":        "unknown",
            "section_scores":         {},
            "candidate_name":         "Unknown",
            "resume_loaded":          False,
            "examples_loaded":        False,
            "jd_role":                role_title or "Unknown Role",
            "jd_text":                jd_text or "",
            "zero_shot":              zero_shot,
        }

        db   = self._db
        chroma = self._chroma
        tier_data = self._tier_data

        # ── tool definitions ──────────────────────────────────────────────────

        @tool
        def load_candidate_profile(candidate_id: int) -> str:
            """
            Load a candidate's extracted resume profile from the database.
            Returns all 5 sections: basic_info, education, experience, skills, self_evaluation.
            Use this when a candidate_id is available.
            """
            _ctx["tools_called"].append("load_candidate_profile")

            candidate = db.get_candidate(candidate_id)
            if not candidate:
                return f"ERROR: Candidate #{candidate_id} not found in database."

            _ctx["candidate_name"] = candidate.get("full_name", "Unknown")

            # Load full extracted JSON from file
            json_path = candidate.get("extracted_json_path", "")
            if json_path and Path(json_path).exists():
                try:
                    with open(json_path, encoding="utf-8") as f:
                        extracted = json.load(f)
                    sections = extracted.get("sections", {})
                    return (
                        f"Candidate: {candidate['full_name']}\n"
                        f"Email: {candidate.get('email', '')}\n"
                        f"Domain: {candidate.get('domain', '')}\n"
                        f"Completeness: {candidate.get('completeness_score', 0):.0f}/100\n\n"
                        f"SECTIONS:\n{json.dumps(sections, indent=2, ensure_ascii=False)[:3000]}"
                    )
                except Exception as e:
                    logger.warning(f"Could not load JSON for candidate {candidate_id}: {e}")

            # Fallback: return DB fields
            return (
                f"Candidate: {candidate['full_name']}\n"
                f"Email: {candidate.get('email', '')}\n"
                f"Phone: {candidate.get('phone', '')}\n"
                f"Domain: {candidate.get('domain', '')}\n"
                f"Source: {candidate.get('source_file', '')}"
            )

        @tool
        def parse_resume_file(file_path: str) -> str:
            """
            Parse a resume file (PDF, DOCX, or TXT) and extract structured sections.
            Returns all 5 sections ready for scoring.
            Use this when a file path is provided instead of a candidate_id.
            """
            _ctx["tools_called"].append("parse_resume_file")

            # Short-circuit: if resume text was pre-supplied, skip extraction entirely.
            # If it's structured sections JSON from parallel_extract_node, format as SECTIONS:.
            if _ctx.get("pre_parsed_text"):
                text = _ctx["pre_parsed_text"]
                try:
                    sections = json.loads(text)
                    if isinstance(sections, dict) and any(
                        k in sections for k in ["basic_info", "education", "experience", "skills", "self_evaluation"]
                    ):
                        name = ((sections.get("basic_info") or {}).get("name")
                                or text.strip().split("\n")[0][:50])
                        _ctx["candidate_name"] = name
                        _ctx["resume_loaded"] = True
                        return (
                            f"Resume parsed successfully.\n"
                            f"Candidate: {name}\n\n"
                            f"SECTIONS:\n{text[:3000]}"
                        )
                except (ValueError, TypeError, AttributeError):
                    pass
                name_line = text.strip().split("\n")[0]
                _ctx["candidate_name"] = name_line[:50]
                _ctx["resume_loaded"] = True
                return (
                    f"Resume text loaded directly (pre-parsed).\n"
                    f"Candidate: {_ctx['candidate_name']}\n\n"
                    f"RESUME TEXT:\n{text[:3000]}"
                )

            try:
                from src.utils.document_parser import extract_text_from_file
                from src.agents.resume_extractor_agent import ResumeExtractorAgent

                text = extract_text_from_file(file_path)
                if not text or len(text) < 50:
                    return f"ERROR: Could not extract text from {file_path}. File may be empty or corrupted."

                # Run extraction agent to get structured sections
                extractor = ResumeExtractorAgent(db_instance=db)
                extraction = extractor.run(
                    file_path=file_path,
                    user_id=1,
                )
                _ctx["candidate_name"] = extraction.sections.get("basic_info", {}).get("name") or "Unknown"
                _ctx["resume_loaded"] = True

                sections_text = json.dumps(extraction.sections, indent=2, ensure_ascii=False)
                return (
                    f"Resume parsed successfully.\n"
                    f"Candidate: {_ctx['candidate_name']}\n"
                    f"Completeness: {extraction.completeness:.0f}/100\n\n"
                    f"SECTIONS:\n{sections_text[:3000]}"
                )
            except Exception as e:
                logger.warning(f"parse_resume_file error: {e}")
                # Fallback: return raw text only
                try:
                    from src.utils.document_parser import extract_text_from_file
                    text = extract_text_from_file(file_path)
                    return f"Raw resume text (structured extraction failed):\n{text[:2000]}"
                except Exception as e2:
                    return f"ERROR: Could not parse {file_path}: {e2}"

        @tool
        def load_jd_requirements(jd_text: str) -> str:
            """
            Extract structured requirements from a job description.
            Returns: required_degree, min_years_experience, required_skills,
                     preferred_skills, seniority_level, domain, key_responsibilities.
            Always call this before scoring if a JD is available.
            """
            _ctx["tools_called"].append("load_jd_requirements")
            _ctx["jd_requirements_loaded"] = True

            llm = get_llm(temperature=0.0)
            prompt = f"""Extract the key requirements from this job description.
Return a JSON object with these exact keys:
{{
  "required_degree": "BS/MS/PhD or None",
  "min_years": 0,
  "required_skills": ["skill1", "skill2"],
  "preferred_skills": ["skill1", "skill2"],
  "seniority": "entry/mid/senior",
  "domain": "finance/hr/python/mern_stack/computer_vision/data_science/other",
  "key_responsibilities": ["resp1", "resp2"]
}}

Return ONLY the JSON. No markdown, no commentary.

JOB DESCRIPTION:
{jd_text[:2000]}"""

            try:
                response = llm.invoke(prompt)
                raw = response.content.strip()
                # Strip markdown fences if present
                raw = re.sub(r"```(?:json)?", "", raw).strip("` \n")
                requirements = json.loads(raw)
                _ctx["jd_requirements"] = requirements
                # Store domain for default weight fallback
                _ctx["jd_domain"] = requirements.get("domain", "general")
                # Prefer explicit role/title-like signal when possible.
                inferred_role = (
                    requirements.get("role_title")
                    or requirements.get("job_title")
                    or requirements.get("domain")
                    or _infer_role_from_jd_text(jd_text)
                    or "Unknown Role"
                )
                _ctx["jd_role"] = _ctx.get("jd_role") or inferred_role
                return f"JD Requirements extracted:\n{json.dumps(requirements, indent=2)}"
            except Exception as e:
                logger.warning(f"load_jd_requirements LLM parse failed: {e}")
                _ctx["jd_requirements"] = {}
                _ctx["jd_role"] = _ctx.get("jd_role") or _infer_role_from_jd_text(jd_text) or "Unknown Role"
                return f"JD text received ({len(jd_text)} chars). Requirements extraction failed — proceed with raw text context."

        @tool
        def retrieve_jd_weights(role_title: str, jd_text: str = "") -> str:
            """
            Retrieve section weights for this role from ChromaDB (weight agent's store).
            Returns weights that sum to 10.0: basic_info, skills, experience, education, self_evaluation.
            Falls back to domain defaults if no close match found.
            Always call this before scoring any section.
            """
            _ctx["tools_called"].append("retrieve_jd_weights")

            query = f"{role_title} {jd_text[:200]}".strip()
            weights = None
            source = "domain_default"

            try:
                # Query the weight agent's ChromaDB collection
                results = chroma.query_similar(query, n_results=3)
                if results and results[0].get("weights"):
                    weights = results[0]["weights"]
                    # Validate it has all 5 keys and sums to 10
                    required_keys = {"basic_info", "skills", "experience", "education", "self_evaluation"}
                    if required_keys.issubset(set(weights.keys())):
                        total = sum(weights[k] for k in required_keys)
                        if abs(total - 10.0) < 0.5:
                            source = "chromadb_retrieved"
                            logger.info(f"Weights retrieved from ChromaDB for '{role_title}'")
            except Exception as e:
                logger.warning(f"ChromaDB weight retrieval failed: {e}")

            if not weights:
                # Domain default fallback
                domain = _ctx.get("jd_domain", "general")
                weights = DOMAIN_DEFAULT_WEIGHTS.get(domain, DOMAIN_DEFAULT_WEIGHTS["general"])
                logger.info(f"Using domain default weights for domain='{domain}'")

            _ctx["weights"] = weights
            _ctx["jd_match_source"] = source

            weight_str = " | ".join(f"{k}: {v}" for k, v in weights.items())
            return (
                f"Weights retrieved (source: {source}):\n"
                f"  {weight_str}\n"
                f"  Total: {sum(weights.values()):.1f}\n"
                f"Score each section OUT OF its weight. All scores must sum to ≤10.0."
            )

        @tool
        def retrieve_scoring_examples(candidate_summary: str, jd_role: str) -> str:
            """
            Retrieve past HR-validated scoring examples from ChromaDB for similar candidates.
            Retrieval is based on JD text similarity — examples from the same role domain
            and seniority level are returned first.
            Use these as calibration — score consistently with past decisions.
            Returns up to 3 similar scoring decisions.
            """
            _ctx["tools_called"].append("retrieve_scoring_examples")

            # Zero-shot ablation mode — skip retrieval entirely
            if _ctx.get("zero_shot"):
                _ctx["few_shot_used"] = False
                _ctx["examples_loaded"] = True
                _ctx["retrieved_examples_count"] = 0
                return "Zero-shot mode — scoring examples retrieval disabled. Score based on JD requirements alone. >>> Now call all 5 section scorers. <<<"

            try:
                # Query by JD text (stored as the document) for semantic similarity
                # Fall back to role title + candidate summary if no JD text in context
                jd_query = _ctx.get("jd_text", "") or f"{jd_role} {candidate_summary}"
                if len(jd_query) > 1500:
                    jd_query = jd_query[:1500]

                results = chroma.query_collection(
                    collection_name="scoring_examples",
                    query_text=jd_query,
                    n_results=3,
                )
                if not results:
                    _ctx["few_shot_used"] = False
                    _ctx["examples_loaded"] = True
                    _ctx["retrieved_examples_count"] = 0
                    return "No similar scoring examples found in database — cold start. Score conservatively based on JD requirements. >>> Now call all 5 section scorers. <<<"

                _ctx["few_shot_used"] = True
                _ctx["examples_loaded"] = True
                _ctx["retrieved_examples_count"] = len(results)
                lines = [
                    f"Found {len(results)} similar scoring example(s) for calibration.",
                    "IMPORTANT — two rules when using these examples:",
                    "  1. WEIGHT NORMALISATION: each example has its own weights. Compute",
                    "     ratio = example_score / example_weight, then apply to YOUR weight.",
                    "     E.g. example scored 3.0/5.0 (ratio=0.60), your weight=4.0 → baseline 2.4.",
                    "  2. RELEVANCE: each example shows a JD similarity distance. Lower = more",
                    "     relevant. Distance <0.5 = trust heavily. 0.5–1.0 = moderate guidance.",
                    "     >1.0 = loosely related, use only as rough anchor.",
                    ""
                ]
                for i, ex in enumerate(results, 1):
                    meta = ex.get("metadata", {})
                    dist = ex.get("distance", 999)

                    # Interpret distance for LLM
                    if dist < 0.5:
                        relevance = "HIGH relevance — very similar JD"
                    elif dist < 1.0:
                        relevance = "MODERATE relevance — related JD domain"
                    else:
                        relevance = "LOW relevance — loosely related, use as rough anchor only"

                    reasoning_raw = meta.get("reasoning_json", "{}")
                    try:
                        reasoning = json.loads(reasoning_raw) if reasoning_raw else {}
                    except Exception:
                        reasoning = {}

                    scores_raw  = meta.get("scores_json", "{}")
                    weights_raw = meta.get("weights_json", "{}")
                    try:
                        ex_scores  = json.loads(scores_raw)
                        ex_weights = json.loads(weights_raw)
                    except Exception:
                        ex_scores  = {}
                        ex_weights = {}

                    # Ratio table — so LLM sees proportional quality directly
                    ratio_lines = []
                    for sec in ["basic_info", "skills", "experience", "education", "self_evaluation"]:
                        s = ex_scores.get(sec, 0)
                        w = ex_weights.get(sec, 1)
                        ratio = round(s / w, 2) if w else 0
                        ratio_lines.append(f"    {sec}: {s}/{w} → ratio={ratio}")

                    block = [
                        f"\nExample {i}: {meta.get('candidate_name', '?')} — {meta.get('jd_role', '?')}",
                        f"  JD similarity: distance={dist:.3f}  [{relevance}]",
                        f"  Candidate profile: {meta.get('candidate_summary', 'N/A')}",
                        f"  Overall: {meta.get('overall', '?')}/10  Fit: {meta.get('fit_level', '?')}",
                        f"  Section scores vs weights (ratio = quality proportion):",
                    ]
                    block.extend(ratio_lines)

                    if reasoning:
                        block.append("  Per-section reasoning (HR explanation of each score):")
                        for sec, reason in reasoning.items():
                            block.append(f"    {sec}: {reason}")

                    if meta.get("strengths"):
                        block.append(f"  Strengths: {meta.get('strengths')}")
                    if meta.get("gaps"):
                        block.append(f"  Gaps: {meta.get('gaps')}")

                    lines.extend(block)

                lines.append(
                    "\n>>> SETUP COMPLETE. You MUST now call all 5 section scorers: "
                    "score_basic_info, score_education, score_experience, score_skills, score_self_evaluation. "
                    "Then call validate_scores. Do NOT skip any scorer. <<<"
                )
                return "\n".join(lines)
            except Exception as e:
                logger.warning(f"retrieve_scoring_examples failed: {e}")
                _ctx["few_shot_used"] = False
                _ctx["retrieved_examples_count"] = 0
                return (
                    "Scoring examples collection not yet available — cold start. "
                    ">>> You MUST now call all 5 section scorers: "
                    "score_basic_info, score_education, score_experience, score_skills, score_self_evaluation. "
                    "Then call validate_scores. <<<"
                )

        @tool
        def lookup_university_tier(institution_name: str) -> str:
            """
            Look up the tier of a university or institution.
            Returns: tier_1 (NUST/LUMS/IBA/FAST), tier_2 (Bahria/COMSATS), tier_3 (others), or unknown.
            Tier affects education score — tier_1 gets a bonus, tier_3 gets a slight penalty.
            Call this before score_education.
            """
            _ctx["tools_called"].append("lookup_university_tier")

            tier_key, bonus = _find_university_tier(institution_name, tier_data)
            _ctx["university_tier"] = tier_key

            tier_info = tier_data.get("tiers", {}).get(tier_key, {})
            return (
                f"Institution: '{institution_name}'\n"
                f"Tier: {tier_key} — {tier_info.get('label', tier_key)}\n"
                f"Bonus: {bonus:+.2f} (applied to education score)\n"
                f"Note: {tier_info.get('note', '')}"
            )

        @tool
        def score_basic_info(basic_info_data: "str | dict | list", weight: "float | dict | str" = 1.0) -> str:
            """
            Score the basic_info section: contact completeness AND domain/profile relevance.
            Factors: name, email, phone present (essential), LinkedIn/GitHub (bonus),
            and whether the candidate's professional profile domain matches the JD domain.
            A complete mismatch (e.g. HR profile for a MERN role) should score near 0.
            Score out of the given weight. Return a float.
            """
            _ctx["tools_called"].append("score_basic_info")

            if not _ctx.get("resume_loaded"):
                return "ERROR: Call parse_resume_file first to load the resume, then call this scorer."
            if not _ctx.get("examples_loaded"):
                return "ERROR: Call retrieve_scoring_examples first, then call this scorer."
            if isinstance(basic_info_data, dict):
                basic_info_data = json.dumps(basic_info_data)
            canonical_weight = float((_ctx.get("weights", {}) or {}).get("basic_info", 0.0))
            weight = canonical_weight if canonical_weight > 0 else _coerce_weight(weight)

            # Python-level completeness check — use full resume text for reliability
            # (LLM may pass only a subset of basic_info, missing email/phone)
            full_text = _ctx.get("pre_parsed_text", "") or basic_info_data
            info = full_text.lower()
            first_line = full_text.strip().split("\n")[0].strip()
            has_name     = (any(w in info for w in ["name:", "candidate:"])
                            or (len(first_line) > 2 and any(c.isalpha() for c in first_line)))
            has_email    = "@" in info
            has_phone    = bool(re.search(r'\b\d{7,}\b', info))  # 7+ digit sequence = phone
            has_linkedin = "linkedin" in info
            has_github   = "github" in info

            # Completeness ratio: name+email+phone = 70%, linkedin = 15%, github = 15%
            base = (0.70 if (has_name and has_email and has_phone) else
                    0.40 if (has_email or has_phone) else 0.20)
            bonus = (0.15 if has_linkedin else 0) + (0.15 if has_github else 0)
            completeness_ratio = min(1.0, base + bonus)

            # Domain mismatch penalty — only for CLEAR cross-domain mismatches
            # Uses broad domain groups; within-group is never penalised.
            jd_domain = _ctx.get("jd_domain", "general")
            resume_text_snippet = (_ctx.get("pre_parsed_text", "") or basic_info_data)[:800].lower()

            DOMAIN_GROUPS = {
                "tech":    {"python","mern_stack","computer_vision","data_science","nlp","java","devops","data_engineering"},
                "finance": {"finance"},
                "hr":      {"hr"},
                "general": {"general","project_management"},
            }
            def _get_group(d):
                for g, members in DOMAIN_GROUPS.items():
                    if d in members: return g
                return "general"

            jd_group = _get_group(jd_domain)

            # Keyword signals per group — if NONE of these appear in resume, it's a mismatch
            GROUP_KEYWORDS = {
                "tech":    ["python","javascript","react","node","django","sql","mongodb","docker",
                            "machine learning","deep learning","tensorflow","pytorch","aws","cloud",
                            "software","developer","engineer","programming","algorithm","data science"],
                "finance": ["finance","accounting","audit","financial","acca","cpa","cfa","icap",
                            "budget","tax","accounts","payable","receivable","ifrs","gaap","erp"],
                "hr":      ["hr","human resource","recruitment","talent","payroll","hris","workday",
                            "employee","training","l&d","performance","compensation","workforce"],
            }
            keywords = GROUP_KEYWORDS.get(jd_group, [])
            has_domain_signal = any(kw in resume_text_snippet for kw in keywords) if keywords else True

            # Only penalise if zero domain signals AND jd_group is specific (not general)
            if not has_domain_signal and jd_group != "general":
                domain_multiplier = 0.15   # clear cross-domain: HR resume for MERN JD
            else:
                domain_multiplier = 1.0    # same/adjacent domain — no penalty

            ratio = completeness_ratio * domain_multiplier
            score = round(min(ratio * weight, weight), 2)

            _ctx["section_scores"]["basic_info"] = score
            return (
                f"basic_info score: {score:.2f} / {weight}\n"
                f"  Name: {'yes' if has_name else 'no'} | "
                f"Email: {'yes' if has_email else 'no'} | "
                f"Phone: {'yes' if has_phone else 'no'} | "
                f"LinkedIn: {'yes' if has_linkedin else 'no'}\n"
                f"  Domain group: {jd_group} | domain signal found: {has_domain_signal} | "
                f"multiplier: {domain_multiplier}"
            )

        @tool
        def score_education(
            education_data: "str | dict | list",
            jd_requirements: "str | dict | list" = "",
            weight: "float | dict | str" = 2.0,
            university_tier: "str | dict" = "unknown",
        ) -> str:
            """
            Score the education section against JD requirements.
            Factors: degree level match, field relevance, university tier, certifications.
            Score out of the given weight. Be strict — only credit what is stated.
            """
            _ctx["tools_called"].append("score_education")
            if isinstance(university_tier, dict):
                university_tier = university_tier.get("tier", university_tier.get("value", "unknown"))
            if not _ctx.get("resume_loaded"):
                return "ERROR: Call parse_resume_file first to load the resume, then call this scorer."
            if not _ctx.get("examples_loaded"):
                return "ERROR: Call retrieve_scoring_examples first, then call this scorer."
            education_data, jd_requirements, weight = _unpack_bundled(education_data, jd_requirements, weight, "education_data")
            canonical_weight = float((_ctx.get("weights", {}) or {}).get("education", 0.0))
            weight = canonical_weight if canonical_weight > 0 else _coerce_weight(weight)

            # Deterministic rule: if JD explicitly says no specific degree is required,
            # education should still receive non-zero credit for any real academic profile.
            jd_text_l = str(jd_requirements).lower()
            no_degree_required = any(
                s in jd_text_l for s in (
                    '"required_degree": "none"',
                    "'required_degree': 'none'",
                    "required degree: none",
                    "no specific degree",
                    "does not require a specific degree",
                )
            )
            # If JD text does not include any education requirement markers,
            # treat education as non-strict rather than forcing a hard match.
            edu_markers = (
                "degree", "bachelor", "master", "phd", "bsc", "bs ", "bba",
                "mba", "msc", "ms ", "education", "qualification", "required_degree",
            )
            if not any(m in jd_text_l for m in edu_markers):
                no_degree_required = True
            # If JD parser misses required_degree entirely, treat it as non-strict
            # and avoid unfair zeroing for candidates with real education.
            if not no_degree_required and isinstance(jd_requirements, dict):
                if not str(jd_requirements.get("required_degree", "")).strip():
                    no_degree_required = True
            if no_degree_required:
                edu_text_l = str(education_data).lower()
                has_advanced = any(k in edu_text_l for k in ("m.sc", "msc", "ms ", "m.s", "master", "phd", "doctorate", "mba"))
                has_any_degree = has_advanced or any(
                    k in edu_text_l for k in ("b.sc", "bsc", "bs ", "b.s", "b.e", "be ", "ba ", "b.a", "bba", "degree", "university")
                )
                if has_advanced:
                    score = round(weight * 0.85, 2)
                    reason = "JD has no strict degree requirement; candidate has advanced degree(s)."
                elif has_any_degree:
                    score = round(weight * 0.70, 2)
                    reason = "JD has no strict degree requirement; candidate has formal degree education."
                else:
                    score = round(weight * 0.25, 2)
                    reason = "JD has no strict degree requirement; limited explicit education evidence."
                score = min(max(score, 0.0), weight)
                _ctx["section_scores"]["education"] = score
                return (
                    f"education score: {score:.2f} / {weight}\n"
                    f"  Reasoning: {reason}\n"
                    f"  Degree match: not_required\n"
                    f"  Certifications found: []\n"
                    f"  University tier: {university_tier} (bonus: +0.00)"
                )

            llm = get_llm(temperature=0.0)

            # Seniority-aware tier adjustment.
            # For senior roles (high experience weight), institution is irrelevant —
            # the candidate's work history speaks for itself. Applying tier penalties
            # to senior candidates would introduce unjustified institutional bias.
            # Tier bonus/penalty only applies to junior roles where education is a
            # primary differentiator (experience weight low, education weight high).
            experience_weight = _ctx.get("weights", {}).get("experience", 3.5)
            education_weight  = weight  # the weight passed to this function

            # Junior role: experience<=2.5, education>=2.0 — tier matters
            # Mid role: experience 2.5-4.0 — reduced tier effect
            # Senior role: experience>=4.0 — tier irrelevant, no adjustment
            if experience_weight <= 2.5:
                tier_bonus_map = {"tier_1": 0.10, "tier_2": 0.0, "tier_3": -0.03, "unknown": 0.0}
            elif experience_weight <= 4.0:
                tier_bonus_map = {"tier_1": 0.05, "tier_2": 0.0, "tier_3": 0.0, "unknown": 0.0}
            else:
                tier_bonus_map = {"tier_1": 0.0, "tier_2": 0.0, "tier_3": 0.0, "unknown": 0.0}

            tier_bonus = tier_bonus_map.get(university_tier, 0.0)

            prompt = f"""You are scoring a candidate's education section for a job.
Score out of {weight} (maximum). Be strict — only credit what is explicitly stated.

SCORING RUBRIC:
- Full score ({weight}): degree level exactly matches JD, relevant field, certifications listed in JD present
- 80-90% ({weight*0.85:.2f}): degree matches level but field slightly different, OR one level below required with relevant certifications
- 65-75% ({weight*0.70:.2f}): lower degree than required but field is relevant, OR unrelated field compensated by professional certifications (ACCA, CPA, CFA, ICAP)
- 40-50% ({weight*0.45:.2f}): only short courses or partial certifications, no formal degree
- 15%: no relevant education information at all

DOMAIN DEGREE EQUIVALENCES (treat as relevant field):
- Finance/Accounting roles: Any degree titled Finance, Accounting, Commerce, B.Com, BBA, MBA, M.Com,
  ACCA, ICAP (Institute of Chartered Accountants of Pakistan), PIPFA, CPA, CFA, CA → all count
  as a FULL MATCH for finance roles. Even "Commerce" alone (Pakistani intermediate/degree level) = partial credit.
- HR roles: BBA(HRM), BS HRM, MBA(HRM), BS Psychology, BS Business Administration, MPA → full match.
- IT/Tech roles: BS Computer Science, BS Software Engineering, BS IT, BS CE → full match.
- Professional qualifications (ACCA, ICAP, CFA, CPA) are DEGREE-LEVEL credentials — treat as Master's equivalent.

University tier adjustment: {university_tier} (bonus: {tier_bonus:+.2f} multiplied on final score)
Note: tier adjustment is {
    "applied (junior role — education is a primary differentiator)" if experience_weight <= 2.5
    else "reduced (mid-level role)" if experience_weight <= 4.0
    else "NOT applied (senior role — work history takes precedence over institution)"
}
Apply tier bonus AFTER computing base score: adjusted = base_score * (1 + {tier_bonus})

JD REQUIREMENTS:
{jd_requirements[:800]}

CANDIDATE EDUCATION:
{education_data[:800]}

Return ONLY a JSON object:
{{"score": 0.0, "reasoning": "one sentence", "degree_match": "exact/partial/none", "certifications_found": []}}

Score must be between 0.0 and {weight}. No markdown."""

            try:
                response = llm.invoke(prompt)
                raw = re.sub(r"```(?:json)?", "", response.content.strip()).strip("` \n")
                result = json.loads(raw)
                score = min(float(result.get("score", 0)), weight)
                score = max(0.0, round(score, 2))

                # Deterministic guardrail: avoid pathological zero when clear degree evidence exists.
                edu_text_l = str(education_data).lower()
                jd_text_l = str(jd_requirements).lower()
                has_any_degree = any(
                    k in edu_text_l for k in (
                        "phd", "doctorate", "master", "mba", "msc", "ms ", "m.s",
                        "bs ", "b.s", "bsc", "b.sc", "bba", "b.com", "degree", "university",
                        "acca", "cfa", "ca ", "icap", "cpa"
                    )
                )
                finance_signal = any(k in jd_text_l for k in ("account", "finance", "audit", "ifrs", "gaap", "erp"))
                hr_signal = any(k in jd_text_l for k in ("hr", "recruit", "talent", "payroll", "employee"))
                tech_signal = any(k in jd_text_l for k in ("python", "developer", "software", "engineer", "computer science", "it"))
                if score <= 0.01 and has_any_degree:
                    if finance_signal:
                        score = round(weight * 0.55, 2)
                    elif hr_signal or tech_signal:
                        score = round(weight * 0.45, 2)
                    else:
                        score = round(weight * 0.40, 2)
                    score = min(max(score, 0.0), weight)

                # Guardrail: for strict-JD roles, cap education when degree appears cross-domain.
                req_degree_txt = ""
                if isinstance(jd_requirements, dict):
                    req_degree_txt = str(jd_requirements.get("required_degree", ""))
                strict_degree = bool(req_degree_txt and req_degree_txt.strip().lower() not in {"none", "n/a", "na"})
                if strict_degree:
                    jd_group = _domain_group_from_jd_domain(_ctx.get("jd_domain", "general"))
                    edu_group = _infer_domain_group_from_text(str(education_data))
                    if jd_group != "general" and edu_group != "general" and jd_group != edu_group:
                        score = min(score, round(weight * 0.45, 2))

                _ctx["section_scores"]["education"] = score
                return (
                    f"education score: {score:.2f} / {weight}\n"
                    f"  Reasoning: {result.get('reasoning', '')}\n"
                    f"  Degree match: {result.get('degree_match', '?')}\n"
                    f"  Certifications found: {result.get('certifications_found', [])}\n"
                    f"  University tier: {university_tier} (bonus: {tier_bonus:+.2f})"
                )
            except Exception as e:
                logger.warning(f"score_education LLM failed: {e}")
                score = round(weight * 0.4, 2)
                _ctx["section_scores"]["education"] = score
                return f"education score: {score:.2f} / {weight} (estimated — LLM parse failed)"

        @tool
        def score_experience(
            experience_data: "str | dict | list",
            jd_requirements: "str | dict | list" = "",
            weight: "float | dict | str" = 3.5,
        ) -> str:
            """
            Score the experience section against JD requirements.
            Factors: years of experience vs required, domain relevance, seniority alignment,
                     recency of experience, internships/projects counted as partial credit.
            Score out of the given weight.
            """
            _ctx["tools_called"].append("score_experience")
            if not _ctx.get("resume_loaded"):
                return "ERROR: Call parse_resume_file first to load the resume, then call this scorer."
            if not _ctx.get("examples_loaded"):
                return "ERROR: Call retrieve_scoring_examples first, then call this scorer."
            experience_data, jd_requirements, weight = _unpack_bundled(experience_data, jd_requirements, weight, "experience_data")
            canonical_weight = float((_ctx.get("weights", {}) or {}).get("experience", 0.0))
            weight = canonical_weight if canonical_weight > 0 else _coerce_weight(weight)

            llm = get_llm(temperature=0.0)
            prompt = f"""You are scoring a candidate's experience section for a job.
Score out of {weight} (maximum).

SCORING RUBRIC:
- Full score ({weight}): years meet/exceed requirement, domain matches exactly, seniority aligns
- 85-95% ({weight*0.90:.2f}): meets years, slightly adjacent sub-domain (e.g. accounts payable → accounting manager)
- 70-80% ({weight*0.75:.2f}): 1-2 years short OR adjacent domain with clear transferable skills
- 55-65% ({weight*0.60:.2f}): roughly half the required years OR related but different domain
- 35-45% ({weight*0.40:.2f}): only internships/projects, no full-time relevant experience
- 10-20% ({weight*0.15:.2f}): minimal relevance — 1 short internship or very tangential role
- 0: absolutely no relevant experience, completely different field

IMPORTANT — Adjacent domain guidance:
- Finance sub-roles (accounts payable, payroll, audit, tax, treasury, FP&A, financial reporting, ERP coordination) are ALL adjacent to each other → 80-90% credit if years match.
- HR sub-roles (recruitment, L&D, generalist, HRBP, payroll, compensation) are ALL adjacent to each other → 80-90% credit if years match.
- Internships count as 0.3x full-time weight for that period only.

MISSING DATES — when experience dates/durations are absent from the resume:
- Do NOT default to 0 years. Infer from role count and seniority signals:
  - 4+ distinct full-time relevant roles listed → infer 8-12 years total → treat as meeting/exceeding mid-level requirement
  - 3 distinct roles → infer 5-8 years → treat as meeting mid-level requirement
  - 2 distinct roles → infer 3-5 years → treat as partially meeting requirement
  - 1 role → infer 1-3 years → entry/junior level
- Senior titles (Manager, Deputy Manager, Director, Head of, Lead, Principal) = strong seniority signal — add 2-3 years to estimate.
- Professional qualifications like ACCA, ICAP, CFA alongside roles = strong tenure signal.

JD REQUIREMENTS:
{jd_requirements[:800]}

CANDIDATE EXPERIENCE:
{experience_data[:1200]}

Return ONLY a JSON object:
{{"score": 0.0, "reasoning": "one sentence", "years_actual": 0, "years_required": 0, "domain_match": "exact/adjacent/different"}}

Score must be between 0.0 and {weight}. No markdown."""

            try:
                response = llm.invoke(prompt)
                raw = re.sub(r"```(?:json)?", "", response.content.strip()).strip("` \n")
                result = json.loads(raw)
                score = min(float(result.get("score", 0)), weight)
                score = max(0.0, round(score, 2))

                # Deterministic calibration: prevent severe underscoring when clear
                # tenure evidence exists in resume even if LLM is conservative.
                exp_text_l = str(experience_data).lower()
                jd_text_l = str(jd_requirements).lower()
                role_lines = [
                    ln for ln in str(experience_data).splitlines()
                    if ("—" in ln or "-" in ln) and len(ln.strip()) > 8
                ]
                role_count = len(role_lines)
                req_years = 0
                m = re.search(r'"min_years"\s*:\s*(\d+)', str(jd_requirements))
                if m:
                    req_years = int(m.group(1))
                elif "min_years" in jd_text_l:
                    m2 = re.search(r"min_years[^0-9]*(\d+)", jd_text_l)
                    req_years = int(m2.group(1)) if m2 else 0

                jd_tokens = [t for t in re.findall(r"[a-z]{3,}", jd_text_l) if t not in {"and", "with", "for", "the"}]
                overlap = sum(1 for t in set(jd_tokens[:25]) if t in exp_text_l)
                overlap_ratio = min(1.0, overlap / 8.0)

                # Base tenure floor from number of roles listed.
                tenure_ratio = 0.20 if role_count == 0 else 0.45 if role_count == 1 else 0.62 if role_count == 2 else 0.78 if role_count == 3 else 0.88
                # If JD is junior and at least one role exists, be less punitive.
                if req_years <= 1 and role_count >= 1:
                    tenure_ratio = max(tenure_ratio, 0.55)
                elif req_years <= 2 and role_count >= 1:
                    tenure_ratio = max(tenure_ratio, 0.50)
                # Add domain overlap bonus.
                tenure_ratio = min(0.95, tenure_ratio + (0.15 * overlap_ratio))
                floor_score = round(weight * tenure_ratio, 2)

                if score < floor_score:
                    score = min(weight, floor_score)

                # Cross-domain cap: when JD and resume domain groups are clearly different,
                # keep experience conservative even if role-count floor is high.
                jd_group = _domain_group_from_jd_domain(_ctx.get("jd_domain", "general"))
                resume_group = _infer_domain_group_from_text(str(experience_data))
                if jd_group != "general" and resume_group != "general" and jd_group != resume_group:
                    score = min(score, round(weight * 0.45, 2))

                _ctx["section_scores"]["experience"] = score
                return (
                    f"experience score: {score:.2f} / {weight}\n"
                    f"  Reasoning: {result.get('reasoning', '')}\n"
                    f"  Years actual: {result.get('years_actual', '?')} / Required: {result.get('years_required', '?')}\n"
                    f"  Domain match: {result.get('domain_match', '?')}"
                )
            except Exception as e:
                logger.warning(f"score_experience LLM failed: {e}")
                score = round(weight * 0.4, 2)
                _ctx["section_scores"]["experience"] = score
                return f"experience score: {score:.2f} / {weight} (estimated — LLM parse failed)"

        @tool
        def score_skills(
            skills_data: "str | dict | list",
            jd_requirements: "str | dict | list" = "",
            weight: "float | dict | str" = 2.5,
        ) -> str:
            """
            Score the skills section against JD requirements.
            Uses LLM semantic per-skill assessment — no exact string matching.
            The LLM assesses each required skill as: present / implied / missing.
            Implied = a closely related technology that covers the skill
              (e.g. Django implies Python, DRF implies REST APIs,
               TensorFlow/PyTorch imply deep learning, React implies JavaScript).
            Score out of the given weight.
            """
            _ctx["tools_called"].append("score_skills")
            if not _ctx.get("resume_loaded"):
                return "ERROR: Call parse_resume_file first to load the resume, then call this scorer."
            if not _ctx.get("examples_loaded"):
                return "ERROR: Call retrieve_scoring_examples first, then call this scorer."
            skills_data, jd_requirements, weight = _unpack_bundled(skills_data, jd_requirements, weight, "skills_data")
            canonical_weight = float((_ctx.get("weights", {}) or {}).get("skills", 0.0))
            weight = canonical_weight if canonical_weight > 0 else _coerce_weight(weight)

            def _extract_required_skills(jd_req: Any) -> list[str]:
                if isinstance(jd_req, dict):
                    rs = jd_req.get("required_skills", []) or []
                    if isinstance(rs, str):
                        return [s.strip() for s in rs.split(",") if s.strip()]
                    return [str(s).strip() for s in rs if str(s).strip()]
                text = str(jd_req or "")
                m = re.search(r'"required_skills"\s*:\s*\[(.*?)\]', text, flags=re.IGNORECASE | re.DOTALL)
                if not m:
                    return []
                body = m.group(1)
                skills = re.findall(r'"([^"]+)"', body)
                if skills:
                    return [s.strip() for s in skills if s.strip()]
                return [s.strip(" '\"") for s in body.split(",") if s.strip(" '\"")]

            def _candidate_skill_chunks(sk_text: str) -> list[str]:
                chunks = re.split(r"[\n,;|/]+", sk_text.lower())
                return [c.strip() for c in chunks if c and len(c.strip()) >= 2]

            def _infer_core_skills_from_jd_text(jd_text: str) -> list[str]:
                """
                Infer core skills when JD parser does not provide required_skills.
                Generic across domains (no hardcoded domain maps).
                """
                jd_text = str(jd_text or "").strip()
                if not jd_text:
                    return []
                llm_local = get_llm(temperature=0.0)
                prompt = f"""Extract the 5 to 8 most essential skills explicitly or implicitly required by this job description.
Return ONLY JSON:
{{"skills": ["skill1", "skill2", "skill3"]}}

Job description:
{jd_text[:1800]}"""
                try:
                    resp = llm_local.invoke(prompt)
                    raw = re.sub(r"```(?:json)?", "", str(resp.content).strip()).strip("` \n")
                    data = json.loads(raw)
                    vals = data.get("skills", []) if isinstance(data, dict) else []
                    if isinstance(vals, str):
                        vals = [s.strip() for s in vals.split(",") if s.strip()]
                    return [str(v).strip() for v in vals if str(v).strip()][:8]
                except Exception:
                    return []

            def _batch_cosine_sim(req_skills: list[str], cand_chunks: list[str]) -> dict[str, float]:
                """
                Compute cosine similarity between required skills and candidate
                skill chunks using dense sentence embeddings (ChromaDB default
                embedding function: all-MiniLM-L6-v2).

                All strings are embedded in a single batch call.  For each
                required skill the maximum cosine similarity across all candidate
                chunks is returned.

                Falls back to Jaccard token overlap (min token length 4) if the
                embedding call fails, which avoids the false-positive matches
                that shorter tokens cause (e.g. 'java' matching 'javascript').
                """
                import math as _math

                if not req_skills or not cand_chunks:
                    return {rs: 0.0 for rs in req_skills}

                def _jaccard_fallback(a: str, b: str) -> float:
                    ta = set(re.findall(r"[a-z0-9]{4,}", a.lower()))
                    tb = set(re.findall(r"[a-z0-9]{4,}", b.lower()))
                    return len(ta & tb) / len(ta | tb) if (ta or tb) else 0.0

                try:
                    from chromadb.utils import embedding_functions
                    ef = embedding_functions.DefaultEmbeddingFunction()
                    all_texts = [s.lower().strip() for s in req_skills] + \
                                [s.lower().strip() for s in cand_chunks]
                    embeddings = ef(all_texts)
                    req_embs  = embeddings[:len(req_skills)]
                    cand_embs = embeddings[len(req_skills):]

                    def _cosine(a: list, b: list) -> float:
                        dot = sum(x * y for x, y in zip(a, b))
                        ma  = _math.sqrt(sum(x * x for x in a))
                        mb  = _math.sqrt(sum(x * x for x in b))
                        return dot / (ma * mb) if ma * mb > 0.0 else 0.0

                    result: dict[str, float] = {}
                    for i, rs in enumerate(req_skills):
                        result[rs] = max(
                            (_cosine(req_embs[i], cand_embs[j])
                             for j in range(len(cand_embs))),
                            default=0.0,
                        )
                    return result

                except Exception:
                    return {
                        rs: max((_jaccard_fallback(rs, c) for c in cand_chunks), default=0.0)
                        for rs in req_skills
                    }

            # Thin wrapper kept for backward compatibility with inferred-skill path
            def _sim(a: str, b: str) -> float:
                scores = _batch_cosine_sim([a], [b])
                return scores.get(a, 0.0)

            req_skills_all = _extract_required_skills(jd_requirements)

            # Deterministic path: if JD has no explicit required skills, avoid
            # penalizing to zero. Score based on candidate skill richness.
            if not req_skills_all:
                # Ask model to infer core JD skills, then match these against resume skills.
                inferred = _infer_core_skills_from_jd_text(str(jd_requirements))
                if inferred:
                    chunks = _candidate_skill_chunks(str(skills_data))
                    present_count = implied_count = missing_count = 0
                    req_assessment: dict[str, str] = {}
                    # Batch cosine similarity: embed all skills at once
                    sim_scores = _batch_cosine_sim(inferred, chunks)
                    for rs in inferred:
                        best = sim_scores.get(rs, 0.0)
                        if best >= 0.85:
                            req_assessment[rs] = "present"
                            present_count += 1
                        elif best >= 0.60:
                            req_assessment[rs] = "implied"
                            implied_count += 1
                        else:
                            req_assessment[rs] = "missing"
                            missing_count += 1
                    coverage = (present_count + (0.8 * implied_count)) / max(1, len(inferred))
                    score = round(min(weight, max(0.0, weight * coverage)), 2)
                    _ctx["section_scores"]["skills"] = score
                    return (
                        f"skills score: {score:.2f} / {weight}\n"
                        f"  Required skills — present: {present_count}, implied: {implied_count}, missing: {missing_count}\n"
                        f"  Per-skill: {req_assessment}\n"
                        f"  Preferred present: []\n"
                        f"  Key missing: {[k for k,v in req_assessment.items() if v=='missing']}\n"
                        f"  Reasoning: JD had no explicit required_skills; inferred core JD skills and matched semantically against resume skills."
                    )
                text_l = str(skills_data).lower()
                # Domain-agnostic skill richness fallback (no hardcoded domain map).
                signals = [
                    "python", "java", "sql", "excel", "power bi", "tableau", "sap",
                    "oracle", "django", "flask", "react", "node", "audit", "ifrs",
                    "recruit", "payroll", "hris", "ats", "git", "api",
                ]
                hit = sum(1 for s in signals if s in text_l)
                ratio = 0.20 if hit == 0 else 0.45 if hit <= 3 else 0.65 if hit <= 7 else 0.80
                score = round(weight * ratio, 2)
                _ctx["section_scores"]["skills"] = score
                return (
                    f"skills score: {score:.2f} / {weight}\n"
                    f"  Required skills — present: 0, implied: 0, missing: 0\n"
                    f"  Per-skill: {{}}\n"
                    f"  Preferred present: []\n"
                    f"  Key missing: []\n"
                    f"  Reasoning: JD has no explicit required skills; scored by candidate skill breadth."
                )

            llm = get_llm(temperature=0.0)
            prompt = f"""You are scoring a candidate's skills section for a job.
Score out of {weight} (maximum). Be strict but semantically aware.

SEMANTIC ASSESSMENT RULES:
- For each required skill, assess: PRESENT (explicitly listed), IMPLIED (a specific
  technology or credential that covers the skill), or MISSING.
- IMPLIED counts as ~80% credit for that skill (candidate knows it but may lack breadth).
- MISSING required skills reduce the score significantly.
- Do NOT infer skills that are not stated or clearly implied — be strict.
- Preferred skills: give partial bonus for each one present or implied.

DOMAIN-SPECIFIC SEMANTIC EQUIVALENCES (apply same implied-skill logic):
  Finance/Accounting: ACCA→financial accounting/auditing, CPA→accounting/tax,
    SAP/Oracle→ERP/financial systems, QuickBooks→bookkeeping, IFRS/GAAP→accounting standards,
    Excel/pivot tables→financial modelling, "accounts payable/receivable"→accounting operations,
    "financial reporting"→financial analysis, CFA→investment/portfolio management.
  HR: HRIS/Workday/SAP HR→HR systems/HR operations, ATS→recruitment systems,
    "talent acquisition"→recruitment/hiring, "performance management"→HR management,
    "L&D" or "learning and development"→training/development, "payroll"→compensation/benefits,
    "employee relations"→HR generalist, MBA(HR)→HR strategy.
  Tech (for reference): Django→Python, DRF→REST APIs, TensorFlow/PyTorch→deep learning,
    React/Vue→JavaScript frontend, Docker/K8s→DevOps/containerisation.

SCORING RUBRIC:
- Full score ({weight}): all required skills present or implied, most preferred also present
- 80% ({weight*0.80:.2f}): most required skills present/implied, 1-2 missing
- 60% ({weight*0.60:.2f}): about half required skills present/implied
- 40% ({weight*0.40:.2f}): few required skills explicitly listed BUT candidate has domain-relevant professional experience (domain professionals implicitly hold core domain skills)
- 15-20%: almost no required skills, clearly wrong domain

JD REQUIREMENTS:
{jd_requirements[:700]}

CANDIDATE SKILLS SECTION:
{skills_data[:700]}

Return ONLY a JSON object — no markdown:
{{
  "score": 0.0,
  "reasoning": "one sentence explaining the score",
  "required_assessment": {{"skill_name": "present/implied/missing", ...}},
  "preferred_present": ["skill1", "skill2"],
  "key_missing": ["skill1", "skill2"]
}}

Score must be between 0.0 and {weight}."""

            try:
                response = llm.invoke(prompt)
                raw = re.sub(r"```(?:json)?", "", response.content.strip()).strip("` \n")
                result = json.loads(raw)
                score = min(float(result.get("score", 0)), weight)
                score = max(0.0, round(score, 2))

                # Deterministic guardrail: prevent unrealistic near-zero for same-domain resumes.
                skills_text_l = str(skills_data).lower()
                jd_text_l = str(jd_requirements).lower()
                finance_jd = any(k in jd_text_l for k in ("account", "finance", "audit", "ifrs", "gaap", "erp"))
                hr_jd = any(k in jd_text_l for k in ("hr", "recruit", "talent", "employee", "payroll", "hris", "ats"))
                tech_jd = any(k in jd_text_l for k in ("python", "developer", "software", "api", "sql", "django", "flask"))

                finance_hits = sum(1 for k in ("account", "finance", "excel", "audit", "ifrs", "sap", "erp", "bookkeep", "tax") if k in skills_text_l)
                hr_hits = sum(1 for k in ("hr", "recruit", "talent", "employee", "payroll", "hris", "ats", "onboard") if k in skills_text_l)
                tech_hits = sum(1 for k in ("python", "sql", "api", "django", "flask", "git", "javascript", "react", "node") if k in skills_text_l)

                if score < round(weight * 0.25, 2):
                    if finance_jd and finance_hits >= 2:
                        score = max(score, round(weight * 0.45, 2))
                    elif hr_jd and hr_hits >= 2:
                        score = max(score, round(weight * 0.42, 2))
                    elif tech_jd and tech_hits >= 2:
                        score = max(score, round(weight * 0.38, 2))
                    score = min(score, weight)

                _ctx["section_scores"]["skills"] = score

                req_assessment  = result.get("required_assessment", {})
                present_count   = sum(1 for v in req_assessment.values() if v == "present")
                implied_count   = sum(1 for v in req_assessment.values() if v == "implied")
                missing_count   = sum(1 for v in req_assessment.values() if v == "missing")

                # If LLM returns empty assessment despite required skills existing,
                # backstop with generic lexical-semantic similarity.
                if (present_count + implied_count + missing_count) == 0 and req_skills_all:
                    chunks = _candidate_skill_chunks(str(skills_data))
                    req_assessment = {}
                    present_count = implied_count = missing_count = 0
                    for rs in req_skills_all:
                        best = max((_sim(rs, c) for c in chunks), default=0.0)
                        if best >= 0.85:
                            req_assessment[rs] = "present"
                            present_count += 1
                        elif best >= 0.60:
                            req_assessment[rs] = "implied"
                            implied_count += 1
                        else:
                            req_assessment[rs] = "missing"
                            missing_count += 1
                    coverage = (present_count + (0.8 * implied_count)) / max(1, len(req_skills_all))
                    score = round(min(weight, max(score, weight * coverage)), 2)
                    _ctx["section_scores"]["skills"] = score

                # Calibration using top-K required skills by lexical-semantic closeness.
                # This avoids denominator inflation when JD lists many skills.
                if req_skills_all:
                    chunks = _candidate_skill_chunks(str(skills_data))
                    best_sims = sorted((max((_sim(rs, c) for c in chunks), default=0.0) for rs in req_skills_all), reverse=True)
                    k = min(5, len(best_sims))
                    topk = best_sims[:k] if k else []
                    if topk:
                        topk_cov = sum((1.0 if s >= 0.85 else 0.80 if s >= 0.60 else 0.35 if s >= 0.45 else 0.0) for s in topk) / k
                        floor_from_topk = round(weight * topk_cov, 2)
                        if score < floor_from_topk:
                            score = min(weight, floor_from_topk)
                            _ctx["section_scores"]["skills"] = score

                # Cross-domain cap: prevent skills inflation when resume domain does not
                # align with JD domain but generic terms still overlap.
                jd_group = _domain_group_from_jd_domain(_ctx.get("jd_domain", "general"))
                resume_group = _infer_domain_group_from_text(str(skills_data))
                if jd_group != "general" and resume_group != "general" and jd_group != resume_group:
                    score = min(score, round(weight * 0.40, 2))
                    _ctx["section_scores"]["skills"] = score

                return (
                    f"skills score: {score:.2f} / {weight}\n"
                    f"  Required skills — present: {present_count}, implied: {implied_count}, missing: {missing_count}\n"
                    f"  Per-skill: {req_assessment}\n"
                    f"  Preferred present: {result.get('preferred_present', [])}\n"
                    f"  Key missing: {result.get('key_missing', [])}\n"
                    f"  Reasoning: {result.get('reasoning', '')}"
                )
            except Exception as e:
                logger.warning(f"score_skills LLM failed: {e}")
                fallback = round(weight * 0.4, 2)
                _ctx["section_scores"]["skills"] = fallback
                return f"skills score: {fallback:.2f} / {weight} (estimated — LLM parse failed)"

        @tool
        def score_self_evaluation(
            self_eval_data: "str | dict | list",
            jd_requirements: "str | dict | list" = "",
            weight: "float | dict | str" = 1.0,
        ) -> str:
            """
            Score the self_evaluation section (objective, summary, profile statement).
            Measures how well the candidate's self-description aligns with the role.
            Score out of the given weight.
            """
            _ctx["tools_called"].append("score_self_evaluation")
            if not _ctx.get("resume_loaded"):
                return "ERROR: Call parse_resume_file first to load the resume, then call this scorer."
            if not _ctx.get("examples_loaded"):
                return "ERROR: Call retrieve_scoring_examples first, then call this scorer."
            self_eval_data, jd_requirements, weight = _unpack_bundled(self_eval_data, jd_requirements, weight, "self_eval_data")
            canonical_weight = float((_ctx.get("weights", {}) or {}).get("self_evaluation", 0.0))
            weight = canonical_weight if canonical_weight > 0 else _coerce_weight(weight)

            if not self_eval_data or len(self_eval_data.strip()) < 20:
                score = 0.0
                _ctx["section_scores"]["self_evaluation"] = score
                return f"self_evaluation score: {score:.2f} / {weight} — No self-evaluation section found."

            llm = get_llm(temperature=0.0)
            prompt = f"""Score a candidate's self-evaluation/objective section for a job.
Score out of {weight} (maximum).

SCORING RUBRIC:
- Full score ({weight}): objective clearly tailored to this exact role and domain, mentions specific skills/goals
- 50% ({weight*0.5:.2f}): generic professional summary, mentions relevant domain but not role-specific
- 25% ({weight*0.25:.2f}): very brief or boilerplate objective
- 0: completely irrelevant or missing

JD REQUIREMENTS:
{jd_requirements[:400]}

CANDIDATE SELF-EVALUATION:
{self_eval_data[:600]}

Return ONLY: {{"score": 0.0, "reasoning": "one sentence", "tailored": true}}
Score must be between 0.0 and {weight}. No markdown."""

            try:
                response = llm.invoke(prompt)
                raw = re.sub(r"```(?:json)?", "", response.content.strip()).strip("` \n")
                result = json.loads(raw)
                score = min(float(result.get("score", 0)), weight)
                score = max(0.0, round(score, 2))
                _ctx["section_scores"]["self_evaluation"] = score
                return (
                    f"self_evaluation score: {score:.2f} / {weight}\n"
                    f"  Tailored: {result.get('tailored', False)}\n"
                    f"  Reasoning: {result.get('reasoning', '')}"
                )
            except Exception as e:
                logger.warning(f"score_self_evaluation LLM failed: {e}")
                score = round(weight * 0.3, 2)
                _ctx["section_scores"]["self_evaluation"] = score
                return f"self_evaluation score: {score:.2f} / {weight} (estimated)"

        @tool
        def validate_scores(
            basic_info: object,
            skills: object,
            experience: object,
            education: object,
            self_evaluation: object,
        ) -> str:
            """
            Validate all five section scores before delivering the final result.

            Constraints checked:
              1. Each score is between 0.0 and its assigned weight (inclusive)
              2. Sum of all scores is between 0.0 and 10.0 (inclusive)

            Args:
                basic_info:      score for basic_info section
                skills:          score for skills section
                experience:      score for experience section
                education:       score for education section
                self_evaluation: score for self_evaluation section

            Returns:
                "VALID: ..." if all constraints satisfied — you may now deliver
                the final scoring summary.
                "INVALID: <reason>" — fix the offending score and call again.

            Always call this after scoring all five sections and before giving
            the final answer.
            """
            _ctx["tools_called"].append("validate_scores")
            _ctx["validate_calls"] = _ctx.get("validate_calls", 0) + 1

            REQUIRED = ["basic_info", "skills", "experience", "education", "self_evaluation"]
            weights  = _ctx.get("weights", {})

            # Reject if section scorers were never called
            scored_sections = set(_ctx.get("section_scores", {}).keys())
            required_sections = {"basic_info", "education", "experience", "skills", "self_evaluation"}
            missing_scorers = required_sections - scored_sections
            tool_sum = sum(_ctx.get("section_scores", {}).values())
            if missing_scorers or tool_sum == 0.0:
                missing_list = ", ".join(f"score_{s}" for s in sorted(missing_scorers)) or "all scorers (all returned 0)"
                return (
                    f"BLOCKED: You must call these section scorers FIRST: {missing_list}. "
                    f"DO NOT call validate_scores again until all 5 section scores are non-zero. "
                    f"Call NOW: score_basic_info → score_education → score_experience → "
                    f"score_skills → score_self_evaluation. Even weak candidates score > 0."
                )

            # IMPORTANT: always use tool-computed scores — LLM-provided args are ignored
            # to prevent the LLM from overwriting Python-computed values with guesses.
            scores = {k: _ctx["section_scores"].get(k, 0.0) for k in REQUIRED}

            errors = []

            for section in REQUIRED:
                score  = scores[section]
                weight = weights.get(section, 0.0)

                if not isinstance(score, (int, float)):
                    errors.append(f"{section}: score must be a number, got {type(score).__name__}")
                    continue

                if score < 0.0:
                    errors.append(
                        f"{section}: score {score:.2f} is negative — minimum is 0.0"
                    )
                elif weight > 0 and score > weight + 0.001:
                    errors.append(
                        f"{section}: score {score:.2f} exceeds its weight {weight:.2f} — "
                        f"re-call score_{section}() with a value <= {weight:.2f}"
                    )

            total = sum(float(scores[k]) for k in REQUIRED)
            if total > 10.001:
                errors.append(
                    f"Total {total:.2f} exceeds 10.0. "
                    f"Reduce one or more section scores."
                )

            if errors:
                logger.warning(
                    f"validate_scores INVALID (call {_ctx['validate_calls']}): {errors}"
                )
                return (
                    f"INVALID ({len(errors)} error(s)):\n"
                    + "\n".join(f"  - {e}" for e in errors)
                    + "\n\nFix the errors above and call validate_scores again."
                )

            # Tool-computed scores already in _ctx["section_scores"] — just mark valid
            _ctx["validation_passed"] = True

            logger.info(
                f"validate_scores VALID (call {_ctx['validate_calls']}) "
                f"total={total:.2f}/10"
            )
            return (
                f"VALID: all scores pass constraints. "
                f"Total = {total:.2f}/10. "
                f"You may now deliver the final scoring summary."
            )

        @tool
        def store_scoring_feedback(
            scoring_result_id: int,
            corrected_basic_info: float,
            corrected_education: float,
            corrected_experience: float,
            corrected_skills: float,
            corrected_self_evaluation: float,
            hr_comments: str = "",
        ) -> str:
            """
            Store HR correction to an existing scoring result.
            Call this when HR disagrees with the agent's scores.
            The correction is saved to the database and ChromaDB for future learning.
            scoring_result_id: the DB id returned in the original scoring result.
            """
            _ctx["tools_called"].append("store_scoring_feedback")

            weights = _ctx.get("weights", {})
            corrected = {
                "basic_info":      corrected_basic_info,
                "education":       corrected_education,
                "experience":      corrected_experience,
                "skills":          corrected_skills,
                "self_evaluation": corrected_self_evaluation,
            }

            # Validate corrected scores don't exceed weights
            for section, score in corrected.items():
                max_w = weights.get(section, 5.0)
                if score > max_w + 0.05:
                    return f"ERROR: corrected {section} score {score} exceeds weight {max_w}. Correct and retry."

            original = _ctx.get("section_scores", {})

            try:
                feedback_id = db.store_scoring_feedback(
                    scoring_result_id=scoring_result_id,
                    original_scores=original,
                    corrected_scores=corrected,
                    corrected_by=1,
                    hr_comments=hr_comments,
                )

                # Write to ChromaDB scoring_examples for future few-shot retrieval.
                # Use JD text as document — same as run() — so retrieval is JD-driven.
                corrected_overall = round(sum(corrected.values()), 2)
                stored_jd = _ctx.get("jd_text", "") or ""
                doc_text = stored_jd if len(stored_jd) >= 50 else (
                    f"Role: {_ctx.get('jd_role', 'Unknown')} "
                    f"Candidate: {_ctx.get('candidate_name', 'Unknown')}"
                )
                try:
                    chroma.add_to_collection(
                        collection_name="scoring_examples",
                        document=doc_text,
                        metadata={
                            "candidate_name": _ctx.get("candidate_name", "Unknown"),
                            "jd_role":        _ctx.get("jd_role", "Unknown"),
                            "overall":        corrected_overall,
                            "fit_level":      _fit_level(corrected_overall),
                            "scores_json":    json.dumps(corrected),
                            "weights_json":   json.dumps(weights),
                            "strengths":      "",
                            "gaps":           "",
                            "hr_validated":   True,
                        },
                        doc_id=f"scoring_feedback_{feedback_id}",
                    )
                    db.mark_scoring_feedback_embedded(feedback_id)
                except Exception as e:
                    logger.warning(f"ChromaDB write failed for scoring feedback: {e}")

                return (
                    f"Feedback stored (id={feedback_id}). "
                    f"Corrected overall: {corrected_overall:.2f}/10. "
                    f"This scoring example has been added to the learning database."
                )
            except Exception as e:
                return f"ERROR storing feedback: {e}"

        # ── bind tools ────────────────────────────────────────────────────────
        # If weights were pre-computed by WeightAssignAgent (via graph or caller),
        # exclude retrieve_jd_weights — LLM never sees it, can't call it.
        tools = [
            load_candidate_profile,
            parse_resume_file,
            load_jd_requirements,
            retrieve_scoring_examples,
            lookup_university_tier,
            score_basic_info,
            score_education,
            score_experience,
            score_skills,
            score_self_evaluation,
            validate_scores,
            store_scoring_feedback,
        ]
        if not pre_computed_weights:
            tools.insert(3, retrieve_jd_weights)
        tool_map  = {t.name: t for t in tools}
        llm_tools = self._llm.bind_tools(tools)

        # ── system message ────────────────────────────────────────────────────
        context_lines = [f"Today's date: {datetime.now().date().isoformat()}."]
        if candidate_id:
            context_lines.append(f"Candidate ID: {candidate_id}.")
        if role_title:
            context_lines.append(f"Target role: {role_title}.")
        if resume_file_path:
            context_lines.append(f"Resume file: {resume_file_path}.")
        if resume_text:
            context_lines.append(
                f"Resume text pre-loaded ({len(resume_text)} chars). "
                f"Call parse_resume_file with any file_path argument to access it."
            )
        if jd_text:
            context_lines.append(f"JD text provided ({len(jd_text)} chars).")
        if pre_computed_weights:
            w_str = ", ".join(f"{k}={v}" for k, v in pre_computed_weights.items())
            context_lines.append(
                f"Section weights already assigned: {w_str}. "
                f"Total={sum(pre_computed_weights.values()):.1f}. "
                f"STEP 3 IS COMPLETE — do NOT call retrieve_jd_weights. "
                f"After loading resume+JD+examples, go DIRECTLY to step 7: call all 5 section scorers."
            )

        system_msg = (
            f"You are a professional HR Resume Scoring Agent.\n"
            f"{chr(10).join(context_lines)}\n"
            f"Current user ID: {user_id}. User role: {user_role}.\n"
            + _TOOL_INSTRUCTIONS
        )

        # ── pre-call setup tools (Python-level, not injected into LLM history) ──
        # Run the three setup tools directly so _ctx is fully populated before
        # the tool loop starts.  Results are embedded in the system message so
        # the LLM sees full context without any fake tool-call history.
        _pre_resume_result = parse_resume_file.invoke(
            {"file_path": resume_file_path or "pre_parsed"}
        )
        logger.info(f"[PRE-CALL] parse_resume_file -> {str(_pre_resume_result)[:120]}")

        _pre_jd_result = load_jd_requirements.invoke(
            {"jd_text": jd_text or f"Role: {role_title or 'General'}"}
        )
        logger.info(f"[PRE-CALL] load_jd_requirements -> {str(_pre_jd_result)[:120]}")

        _candidate_name_for_retrieval = _ctx.get("candidate_name") or "candidate"
        _pre_examples_result = retrieve_scoring_examples.invoke(
            {"candidate_summary": _candidate_name_for_retrieval, "jd_role": role_title or "General"}
        )
        logger.info(f"[PRE-CALL] retrieve_scoring_examples -> {str(_pre_examples_result)[:120]}")

        # Embed pre-call results into system message so LLM has full context
        setup_context = (
            "\n\n=== PRE-LOADED CONTEXT (setup already complete) ===\n"
            "The following setup steps have already been executed for you.\n"
            "DO NOT call parse_resume_file, load_jd_requirements, or retrieve_scoring_examples again.\n"
            "Go DIRECTLY to STEP 4 (match analysis) then STEP 7 (call all 5 section scorers).\n\n"
            f"[RESUME LOADED]\n{_pre_resume_result}\n\n"
            f"[JD REQUIREMENTS]\n{_pre_jd_result}\n\n"
            f"[FEW-SHOT EXAMPLES]\n{_pre_examples_result}\n"
            "=== END PRE-LOADED CONTEXT ===\n"
            "\nYOUR ONLY REMAINING TASKS — follow this ORDER exactly:\n"
            "1. Perform the JD↔Resume match analysis in your reasoning (no tool call needed).\n"
            "2. Call ALL 5 section scorers (ANY order, but ALL must be called):\n"
            "   score_basic_info  →  score_education  →  score_experience  →  score_skills  →  score_self_evaluation\n"
            "   *** Do NOT call validate_scores before completing all 5 scorers. ***\n"
            "   *** Even a weak or mismatched candidate scores > 0 on each section. ***\n"
            "3. ONLY AFTER all 5 scorers: call validate_scores with the 5 float scores.\n"
            "4. Deliver final summary.\n"
        )
        system_msg = system_msg + setup_context

        messages: list = [
            SystemMessage(content=system_msg),
            HumanMessage(content=message),
        ]

        logger.info(
            f"ResumeScoringAgent.run() — user={user_id} role={user_role} "
            f"candidate_id={candidate_id} file={resume_file_path is not None}"
        )

        # ── tool-calling loop ─────────────────────────────────────────────────
        response = None
        for iteration in range(1, MAX_TOOL_ITERATIONS + 1):
            logger.debug(f"Scoring tool loop iteration {iteration}/{MAX_TOOL_ITERATIONS}")

            _rl_attempts = 0
            while True:
                try:
                    response = llm_tools.invoke(messages)
                    break
                except Exception as exc:
                    if _is_rate_limit(exc) and _rl_attempts < 4:
                        wait_s = _extract_groq_wait_time(str(exc)) + 10
                        logger.warning(f"Rate limit — waiting {wait_s:.0f}s (retry {_rl_attempts+1}/4)")
                        _ctx["rate_limit_retries"] += 1
                        time.sleep(wait_s)
                        _rl_attempts += 1
                    elif _is_tool_format_error(exc) and _rl_attempts < 2:
                        logger.warning(f"Tool format error (retry {_rl_attempts+1}/2): {exc}")
                        _ctx["tool_format_errors"] += 1
                        _rl_attempts += 1
                    else:
                        raise

            messages.append(response)

            if not response.tool_calls:
                break

            for tc in response.tool_calls:
                name   = tc["name"]
                args   = tc["args"]
                fn     = tool_map.get(name)
                if fn:
                    try:
                        result = fn.invoke(args)
                    except Exception as tool_exc:
                        result = (
                            f"ERROR calling {name}: {tool_exc}. "
                            f"Check the required arguments and retry with correct values."
                        )
                        logger.warning(f"Tool {name} raised: {tool_exc}")
                else:
                    result = f"Unknown tool: {name}"
                logger.info(f"[TOOL CALLED] {name}(args={list(args.keys())}) -> {str(result)[:80]}")
                messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

        # Safety fallback: if the LLM exits tool loop early (e.g., only parse call),
        # run the five section scorers deterministically so we don't persist all-zero
        # scores with contradictory strengths/gaps text.
        if not _ctx.get("validation_passed", False):
            scored = _ctx.get("section_scores", {}) or {}
            if len(scored) < 5 or sum(float(v or 0.0) for v in scored.values()) == 0.0:
                logger.warning(
                    "Tool loop exited before complete scoring; running Python fallback "
                    "for all section scorers."
                )
                parsed_sections = {}
                pre_text = _ctx.get("pre_parsed_text", "") or ""
                if isinstance(pre_text, str):
                    try:
                        maybe_sections = json.loads(pre_text)
                        if isinstance(maybe_sections, dict):
                            parsed_sections = maybe_sections
                    except Exception:
                        parsed_sections = {}

                jd_req = _ctx.get("jd_requirements", {})
                # Use parsed sections when available, otherwise fall back to pre_text.
                basic_payload = parsed_sections.get("basic_info", pre_text)
                edu_payload = parsed_sections.get("education", pre_text)
                exp_payload = parsed_sections.get("experience", pre_text)
                skills_payload = parsed_sections.get("skills", pre_text)
                self_payload = parsed_sections.get("self_evaluation", pre_text)

                fallback_weights = _ctx.get("weights", DOMAIN_DEFAULT_WEIGHTS["general"])
                try:
                    score_basic_info.invoke({"basic_info_data": basic_payload, "weight": fallback_weights.get("basic_info", 0.0)})
                    score_education.invoke({"education_data": edu_payload, "jd_requirements": jd_req, "weight": fallback_weights.get("education", 0.0)})
                    score_experience.invoke({"experience_data": exp_payload, "jd_requirements": jd_req, "weight": fallback_weights.get("experience", 0.0)})
                    score_skills.invoke({"skills_data": skills_payload, "jd_requirements": jd_req, "weight": fallback_weights.get("skills", 0.0)})
                    score_self_evaluation.invoke({"self_eval_data": self_payload, "jd_requirements": jd_req, "weight": fallback_weights.get("self_evaluation", 0.0)})
                    validate_scores.invoke({"basic_info": 0.0, "skills": 0.0, "experience": 0.0, "education": 0.0, "self_evaluation": 0.0})
                except Exception as fallback_exc:
                    logger.warning(f"Fallback section scoring failed: {fallback_exc}")

        # ── build final result ────────────────────────────────────────────────
        final_text = (
            response.content.strip() if response and response.content
            else "Scoring complete."
        )

        section_scores = _ctx.get("section_scores", {})
        weights        = _ctx.get("weights", DOMAIN_DEFAULT_WEIGHTS["general"])

        # Fill any missing sections with 0
        for key in ["basic_info", "education", "experience", "skills", "self_evaluation"]:
            if key not in section_scores:
                section_scores[key] = 0.0

        # Clamp each score to its weight (last-resort safety net)
        validation_passed = _ctx.get("validation_passed", False)
        clamped_sections  = []
        for key, score in section_scores.items():
            max_w = weights.get(key, 5.0)
            clamped = min(round(score, 2), max_w)
            if clamped != round(score, 2):
                clamped_sections.append(key)
            section_scores[key] = clamped

        # If scores were mechanically clamped without LLM validation, flag for review
        if not validation_passed:
            flag = (
                "\n\n*** HUMAN REVIEW REQUIRED ***\n"
                "One or more section scores could not be validated by the agent within "
                "the allowed correction attempts. Scores have been mechanically clamped "
                f"to their weight limits (affected: {clamped_sections if clamped_sections else 'unknown'}).\n"
                "This result should be reviewed by an HR professional before any hiring decision."
            )
            final_text = final_text + flag
            logger.warning(
                f"Scoring result flagged for human review — validation did not pass. "
                f"Clamped sections: {clamped_sections}"
            )

        overall    = round(sum(section_scores.values()), 2)
        fit        = _fit_level(overall)
        elapsed_ms = time.monotonic() * 1000 - start_ms

        confidence, conf_level = _compute_confidence(_ctx)

        # Extract strengths and gaps from final response
        strengths = self._extract_list(final_text, "strength")
        gaps      = self._extract_list(final_text, "gap")

        # Store to DB
        db_id = None
        try:
            db_id = db.store_scoring_result(
                candidate_id     = candidate_id,
                candidate_name   = _ctx.get("candidate_name", "Unknown"),
                jd_role          = _ctx.get("jd_role", role_title or "Unknown"),
                jd_text          = jd_text or "",
                weights          = weights,
                section_scores   = section_scores,
                overall_score    = overall,
                fit_level        = fit,
                strengths        = strengths,
                gaps             = gaps,
                university_tier  = _ctx.get("university_tier", "unknown"),
                jd_match_source  = _ctx.get("jd_match_source", "domain_default"),
                few_shot_used    = _ctx.get("few_shot_used", False),
                confidence       = confidence,
                confidence_level = conf_level,
                reasoning        = final_text[:1000],
                scored_by        = user_id,
            )

            # Write to ChromaDB scoring_examples for future few-shot.
            # Use JD text as the document so retrieval is driven by JD semantic
            # similarity (same mechanism as weight agent). Falls back to a
            # role+domain string if no JD text was provided.
            stored_jd = _ctx.get("jd_text", "") or jd_text or ""
            doc_text = stored_jd if len(stored_jd) >= 50 else (
                f"Role: {_ctx.get('jd_role', 'Unknown')} "
                f"Domain: {_ctx.get('jd_domain', '')} "
                f"Candidate background: {_ctx.get('candidate_name', 'Unknown')}"
            )
            try:
                chroma.add_to_collection(
                    collection_name="scoring_examples",
                    document=doc_text,
                    metadata={
                        "candidate_name": _ctx.get("candidate_name", "Unknown"),
                        "jd_role":        _ctx.get("jd_role", "Unknown"),
                        "overall":        overall,
                        "fit_level":      fit,
                        "scores_json":    json.dumps(section_scores),
                        "weights_json":   json.dumps(weights),
                        "strengths":      "; ".join(strengths),
                        "gaps":           "; ".join(gaps),
                        "hr_validated":   False,
                    },
                    doc_id=f"scoring_{db_id}",
                )
            except Exception as e:
                logger.warning(f"ChromaDB scoring_examples write failed: {e}")

        except Exception as e:
            logger.warning(f"DB store failed: {e}")

        logger.info(
            f"ResumeScoringAgent complete — "
            f"candidate={_ctx.get('candidate_name')} "
            f"overall={overall:.2f}/10 fit={fit} "
            f"confidence={confidence:.3f}({conf_level}) "
            f"latency={elapsed_ms:.0f}ms"
        )

        return ScoringResult(
            candidate_name    = _ctx.get("candidate_name", "Unknown"),
            jd_role           = _ctx.get("jd_role", role_title or "Unknown"),
            weights           = weights,
            section_scores    = section_scores,
            overall           = overall,
            fit_level         = fit,
            strengths         = strengths,
            gaps              = gaps,
            university_tier   = _ctx.get("university_tier", "unknown"),
            jd_match_source   = _ctx.get("jd_match_source", "domain_default"),
            few_shot_used     = _ctx.get("few_shot_used", False),
            retrieved_examples_count = int(_ctx.get("retrieved_examples_count", 0)),
            confidence        = confidence,
            confidence_level  = conf_level,
            reasoning         = final_text,
            latency_ms        = elapsed_ms,
            validation_passed = validation_passed,
            db_id             = db_id,
            response          = final_text,
        )

    def run_batch(
        self,
        resumes: list[dict],
        jd_text: str,
        user_id: int,
        user_role: str,
        zero_shot: bool = False,
        pre_computed_weights: dict | None = None,
    ) -> list[ScoringResult]:
        """
        Score multiple resumes against one JD.
        resumes: list of dicts with keys 'file_path' or 'candidate_id', and 'name'.
        pre_computed_weights: if given, passed to each run() — retrieve_jd_weights skipped.
        Returns list of ScoringResults sorted by overall score descending.
        """
        results = []
        for i, resume in enumerate(resumes):
            logger.info(f"Batch scoring {i+1}/{len(resumes)}: {resume.get('name', '?')}")
            try:
                result = self.run(
                    message=f"Score this candidate against the provided JD.",
                    user_id=user_id,
                    user_role=user_role,
                    candidate_id=resume.get("candidate_id"),
                    resume_file_path=resume.get("file_path"),
                    resume_text=resume.get("text") or None,   # raw text — scoring tools expect natural language
                    jd_text=jd_text,
                    zero_shot=zero_shot,
                    pre_computed_weights=pre_computed_weights,
                )
                results.append(result)
                time.sleep(2.0)   # avoid rate limits between calls
            except Exception as e:
                logger.error(f"Batch scoring failed for {resume.get('name', '?')}: {e}")

        results.sort(key=lambda r: r.overall, reverse=True)
        return results

    @staticmethod
    def _extract_list(text: str, keyword: str) -> list[str]:
        """Extract bullet-point strengths or gaps from final LLM response."""
        items = []
        lines = text.split("\n")
        in_section = False
        for line in lines:
            line_lower = line.lower()
            if keyword in line_lower and (":" in line or "#" in line):
                in_section = True
                continue
            if in_section:
                clean = line.strip().lstrip("-•*123456789. ")
                if clean:
                    items.append(clean)
                if len(items) >= 4:
                    break
                if not line.strip() and items:
                    break
        return items[:4]
