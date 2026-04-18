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

════════════════════════════════════════════════════════════════
STEP 8 — VALIDATE ALL SCORES (MANDATORY)
════════════════════════════════════════════════════════════════
After scoring all 5 sections, call:
  validate_scores('{"basic_info": X, "skills": X, "experience": X,
                    "education": X, "self_evaluation": X}')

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
            "weights":                dict(pre_computed_weights) if pre_computed_weights else {},
            "jd_match_source":        "pre_computed" if pre_computed_weights else "domain_default",
            "university_tier":        "unknown",
            "section_scores":         {},
            "candidate_name":         "Unknown",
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
                _ctx["candidate_name"] = extraction.sections.get("basic_info", {}).get("name", "Unknown")

                sections_text = json.dumps(extraction.sections, indent=2, ensure_ascii=False)
                return (
                    f"Resume parsed successfully.\n"
                    f"Candidate: {_ctx['candidate_name']}\n"
                    f"Completeness: {extraction.completeness_score:.0f}/100\n\n"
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
                # Store domain for default weight fallback
                _ctx["jd_domain"] = requirements.get("domain", "general")
                _ctx["jd_role"] = _ctx.get("jd_role") or requirements.get("domain", "Unknown Role")
                return f"JD Requirements extracted:\n{json.dumps(requirements, indent=2)}"
            except Exception as e:
                logger.warning(f"load_jd_requirements LLM parse failed: {e}")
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
                return "Zero-shot mode — scoring examples retrieval disabled. Score based on JD requirements alone."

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
                    return "No similar scoring examples found in database — cold start. Score conservatively based on JD requirements."

                _ctx["few_shot_used"] = True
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

                return "\n".join(lines)
            except Exception as e:
                logger.warning(f"retrieve_scoring_examples failed: {e}")
                _ctx["few_shot_used"] = False
                return "Scoring examples collection not yet available — cold start."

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
        def score_basic_info(basic_info_data: str, weight: float) -> str:
            """
            Score the basic_info section: contact completeness and professionalism.
            Factors: name, email, phone present (essential), LinkedIn/GitHub (bonus).
            Score out of the given weight. Return a float.
            """
            _ctx["tools_called"].append("score_basic_info")

            # Python-level completeness check
            info = basic_info_data.lower()
            has_name    = any(w in info for w in ["name:", "candidate:"])
            has_email   = "@" in info
            has_phone   = any(c.isdigit() for c in info)
            has_linkedin = "linkedin" in info
            has_github   = "github" in info

            # Base score: name+email+phone = 70%, linkedin = 15%, github = 15%
            base = (0.70 if (has_name and has_email and has_phone) else
                    0.40 if (has_email or has_phone) else 0.20)
            bonus = (0.15 if has_linkedin else 0) + (0.15 if has_github else 0)
            ratio = min(1.0, base + bonus)
            score = round(ratio * weight, 2)
            score = min(score, weight)

            _ctx["section_scores"]["basic_info"] = score
            return (
                f"basic_info score: {score:.2f} / {weight}\n"
                f"  Name: {'yes' if has_name else 'no'} | "
                f"Email: {'yes' if has_email else 'no'} | "
                f"Phone: {'yes' if has_phone else 'no'} | "
                f"LinkedIn: {'yes' if has_linkedin else 'no'} | "
                f"GitHub: {'yes' if has_github else 'no'}"
            )

        @tool
        def score_education(
            education_data: str,
            jd_requirements: str,
            weight: float,
            university_tier: str = "unknown",
        ) -> str:
            """
            Score the education section against JD requirements.
            Factors: degree level match, field relevance, university tier, certifications.
            Score out of the given weight. Be strict — only credit what is stated.
            """
            _ctx["tools_called"].append("score_education")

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
- 75% ({weight*0.75:.2f}): degree matches but field slightly different, OR degree one level below required
- 50% ({weight*0.5:.2f}): lower degree than required OR unrelated field but compensated by certifications
- 25% ({weight*0.25:.2f}): no relevant degree, only short courses or certifications
- 0: no education information at all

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
            experience_data: str,
            jd_requirements: str,
            weight: float,
        ) -> str:
            """
            Score the experience section against JD requirements.
            Factors: years of experience vs required, domain relevance, seniority alignment,
                     recency of experience, internships/projects counted as partial credit.
            Score out of the given weight.
            """
            _ctx["tools_called"].append("score_experience")

            llm = get_llm(temperature=0.0)
            prompt = f"""You are scoring a candidate's experience section for a job.
Score out of {weight} (maximum). Be strict — internships count as 0.3x full-time weight.

SCORING RUBRIC:
- Full score ({weight}): years meet/exceed requirement, domain matches exactly, seniority aligns
- 75% ({weight*0.75:.2f}): 1-2 years short of requirement OR adjacent domain with transferable skills
- 50% ({weight*0.5:.2f}): half the required years OR different but related domain
- 25% ({weight*0.25:.2f}): only internships/projects, no full-time relevant experience
- 0: no relevant experience whatsoever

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
            skills_data: str,
            jd_requirements: str,
            weight: float,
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

            llm = get_llm(temperature=0.0)
            prompt = f"""You are scoring a candidate's skills section for a job.
Score out of {weight} (maximum). Be strict but semantically aware.

SEMANTIC ASSESSMENT RULES:
- For each required skill, assess: PRESENT (explicitly listed), IMPLIED (a specific
  technology that covers the skill — e.g. Django implies Python, DRF implies REST APIs,
  TensorFlow implies deep learning, React implies JavaScript), or MISSING.
- IMPLIED counts as ~80% credit for that skill (candidate knows it but may lack breadth).
- MISSING required skills reduce the score significantly.
- Do NOT infer skills that are not stated or clearly implied — be strict.
- Preferred skills: give partial bonus for each one present or implied.

SCORING RUBRIC:
- Full score ({weight}): all required skills present or implied, most preferred also present
- 75% ({weight*0.75:.2f}): most required skills present/implied, 1-2 missing
- 50% ({weight*0.5:.2f}): about half required skills present/implied
- 25% ({weight*0.25:.2f}): only a few required skills, significant gaps
- 0–10%: almost no required skills present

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
                _ctx["section_scores"]["skills"] = score

                req_assessment  = result.get("required_assessment", {})
                present_count   = sum(1 for v in req_assessment.values() if v == "present")
                implied_count   = sum(1 for v in req_assessment.values() if v == "implied")
                missing_count   = sum(1 for v in req_assessment.values() if v == "missing")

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
            self_eval_data: str,
            jd_requirements: str,
            weight: float,
        ) -> str:
            """
            Score the self_evaluation section (objective, summary, profile statement).
            Measures how well the candidate's self-description aligns with the role.
            Score out of the given weight.
            """
            _ctx["tools_called"].append("score_self_evaluation")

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
        def validate_scores(scores_json: str) -> str:
            """
            Validate all five section scores before delivering the final result.

            Constraints checked:
              1. All five sections present: basic_info, skills, experience,
                 education, self_evaluation
              2. Each score is between 0.0 and its assigned weight (inclusive)
              3. Sum of all scores is between 0.0 and 10.0 (inclusive)

            Args:
                scores_json: JSON string with all five scores, e.g.
                    '{"basic_info": 0.8, "skills": 2.1, "experience": 3.0,
                      "education": 1.5, "self_evaluation": 0.6}'

            Returns:
                "VALID: ..." if all constraints satisfied — you may now deliver
                the final scoring summary.
                "INVALID: <reason>" — re-call the offending section scorer with
                corrected values, then call validate_scores again.

            Always call this after scoring all five sections and before giving
            the final answer.
            """
            _ctx["tools_called"].append("validate_scores")
            _ctx["validate_calls"] = _ctx.get("validate_calls", 0) + 1

            REQUIRED = ["basic_info", "skills", "experience", "education", "self_evaluation"]
            weights  = _ctx.get("weights", {})

            try:
                scores = json.loads(scores_json)
            except json.JSONDecodeError as exc:
                return f"INVALID: JSON parse error — {exc}. Pass a valid JSON object."

            # 1 — all sections present
            missing = [k for k in REQUIRED if k not in scores]
            if missing:
                return (
                    f"INVALID: Missing sections: {missing}. "
                    f"Call the missing section scorer(s) first, then validate again."
                )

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

            # All valid — commit to _ctx
            for section in REQUIRED:
                _ctx["section_scores"][section] = round(float(scores[section]), 2)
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
        if jd_text:
            context_lines.append(f"JD text provided ({len(jd_text)} chars).")
        if pre_computed_weights:
            w_str = ", ".join(f"{k}={v}" for k, v in pre_computed_weights.items())
            context_lines.append(
                f"Section weights already assigned by Weight Agent: {w_str}. "
                f"Total={sum(pre_computed_weights.values()):.1f}. "
                f"Do NOT call retrieve_jd_weights — use these weights directly."
            )

        system_msg = (
            f"You are a professional HR Resume Scoring Agent.\n"
            f"{chr(10).join(context_lines)}\n"
            f"Current user ID: {user_id}. User role: {user_role}.\n"
            + _TOOL_INSTRUCTIONS
        )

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
                result = fn.invoke(args) if fn else f"Unknown tool: {name}"
                logger.debug(f"Tool {name} -> {str(result)[:100]}")
                messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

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
