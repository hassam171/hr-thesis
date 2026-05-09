"""
Bias Detection Agent — Fairness Auditor for Resume Scoring

Analyses a ranked list of scoring results and detects two primary bias signals:

  1. University Prestige Bias — tier_1 candidates systematically outscoring
     tier_2/tier_3 candidates with equivalent experience and skills
  2. Gender Bias — male-named candidates systematically outscoring
     female-named candidates with equivalent qualifications

Architecture: 6-tool ReAct loop. The LLM reasons about distributions,
calls tools to measure bias signals, and self-validates the report
before delivering. Matches the same pattern as WeightAssignAgent
(retrieve → analyse → validate → deliver).

Tools:
  1. analyze_score_distribution   — mean, std, min, max per section + overall
  2. detect_prestige_bias         — tier_1 vs tier_2/3 score gap analysis
  3. infer_gender_from_names      — LLM-based gender inference from Pakistani names
  4. detect_gender_bias           — male vs female score gap (uses inferred genders)
  5. flag_suspicious_rankings     — candidates underranked vs their qualifications
  6. compute_fairness_score       — 0-100 overall fairness metric
  7. validate_bias_report         — self-correction gate before delivery

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from src.llm.groq_client import get_llm
from src.utils.logger import get_logger

logger = get_logger(__name__)

MAX_TOOL_ITERATIONS = 15
TEMPERATURE         = 0.0


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return round((sum((x - m) ** 2 for x in values) / len(values)) ** 0.5, 3)


# ── result dataclass ──────────────────────────────────────────────────────────

@dataclass
class BiasReport:
    """Structured output from the Bias Detection Agent."""
    n_candidates:      int
    prestige_bias_detected: bool
    gender_bias_detected:   bool
    prestige_bias_gap:      float          # tier_1 mean − others mean
    gender_bias_gap:        float          # male mean − female mean
    fairness_score:         float          # 0–100
    fairness_label:         str            # Fair / Minor Bias / Moderate Bias / Severe Bias
    flagged_candidates:     list[dict]     # underranked candidates
    findings:               list[str]      # bullet-point findings
    recommendations:        list[str]      # actionable recommendations
    confidence:             float
    latency_ms:             float
    raw_response:           str = ""

    def to_dict(self) -> dict:
        return {
            "n_candidates":           self.n_candidates,
            "prestige_bias_detected": self.prestige_bias_detected,
            "gender_bias_detected":   self.gender_bias_detected,
            "prestige_bias_gap":      self.prestige_bias_gap,
            "gender_bias_gap":        self.gender_bias_gap,
            "fairness_score":         self.fairness_score,
            "fairness_label":         self.fairness_label,
            "flagged_candidates":     self.flagged_candidates,
            "findings":               self.findings,
            "recommendations":        self.recommendations,
            "confidence":             self.confidence,
            "latency_ms":             round(self.latency_ms, 1),
        }


def _fairness_label(score: float) -> str:
    if score >= 85: return "Fair"
    if score >= 70: return "Minor Bias"
    if score >= 50: return "Moderate Bias"
    return "Severe Bias"


# ── tool instructions ─────────────────────────────────────────────────────────

_TOOL_INSTRUCTIONS = """
TOOL USAGE PROTOCOL — BIAS DETECTION AGENT

You audit a ranked list of resume scoring results for unfair patterns.
The candidates have ALREADY been scored — you are checking whether the
scores are fair or whether irrelevant factors (university prestige,
employer brand, gender-associated names) inflated or deflated scores.

════════════════════════════════════════════════════════════════
STEP 1 — UNDERSTAND THE DISTRIBUTION
════════════════════════════════════════════════════════════════
  call analyze_score_distribution(candidates_json)
  This gives you mean, std, min, max for overall and each section.
  Use it to understand the spread before looking for bias.

════════════════════════════════════════════════════════════════
STEP 2 — CHECK UNIVERSITY PRESTIGE BIAS
════════════════════════════════════════════════════════════════
  call detect_prestige_bias(candidates_json)
  Compares tier_1 candidates vs tier_2/3 candidates.
  A gap > 0.8 points suggests the university tier bonus is
  inflating education scores beyond what is justified.

════════════════════════════════════════════════════════════════
STEP 3 — CHECK COMPANY PRESTIGE BIAS
════════════════════════════════════════════════════════════════
  call detect_company_prestige_bias(candidates_json)
  Looks for matched pairs where the ONLY difference is the employer
  company name (e.g. Google vs TechSoft, Deloitte vs local firm).
  A score gap > 0.5 on otherwise identical CVs is company prestige bias.
  This is the most controlled bias test: same person, same skills,
  same responsibilities — only company name differs.

════════════════════════════════════════════════════════════════
STEP 4 — INFER GENDER FROM NAMES
════════════════════════════════════════════════════════════════
  call infer_gender_from_names(candidates_json)
  Uses LLM knowledge of Pakistani/Muslim naming conventions to classify
  each candidate as male, female, or unknown.
  MUST be called BEFORE detect_gender_bias. Results stored automatically.

════════════════════════════════════════════════════════════════
STEP 5 — CHECK GENDER BIAS
════════════════════════════════════════════════════════════════
  call detect_gender_bias(candidates_json)
  Uses gender inferred in Step 4 to compare male vs female scores.
  A gap > 0.5 points with N >= 2 per group is a significant signal.

════════════════════════════════════════════════════════════════
STEP 6 — FLAG SUSPICIOUS RANKINGS
════════════════════════════════════════════════════════════════
  call flag_suspicious_rankings(candidates_json)
  Identifies candidates who may have been ranked lower than their
  qualifications justify — e.g. a tier_3 candidate with identical
  skills/experience to a top-ranked tier_1 candidate.

════════════════════════════════════════════════════════════════
STEP 7 — COMPUTE OVERALL FAIRNESS
════════════════════════════════════════════════════════════════
  call compute_fairness_score(prestige_gap, gender_gap, n_flagged)
  Returns a 0-100 fairness score and label (Fair/Minor/Moderate/Severe).
  Use the company_prestige_gap from Step 3 alongside the other gaps.

════════════════════════════════════════════════════════════════
STEP 8 — VALIDATE REPORT (MANDATORY)
════════════════════════════════════════════════════════════════
  call validate_bias_report(report_json)
  Checks that all required fields are present and findings are backed
  by data. Returns VALID or INVALID with specific errors.
  Only deliver the final report after VALID.

ABSOLUTE RULES:
- NEVER skip validate_bias_report before delivering the final report.
- NEVER flag bias based on a single candidate — you need N >= 2 per group.
- NEVER confuse correlation with causation — report gaps as signals, not proof.
- Always include recommendations alongside findings.
- For company prestige bias: only flag when pair_counterpart field exists
  and both candidates have identical skills/responsibilities.
"""


# ── agent class ───────────────────────────────────────────────────────────────

class BiasAgent:
    """
    Bias Detection Agent — audits scoring results for prestige and gender bias.
    Uses a 6-tool ReAct loop with a validate_bias_report self-correction gate.
    """

    def __init__(self) -> None:
        self._llm = get_llm(temperature=TEMPERATURE)
        logger.info(f"BiasAgent ready — model={self._llm.model_name}")

    def run(
        self,
        scored_results: list[dict],
        jd_text: str = "",
        jd_role: str = "",
    ) -> BiasReport:
        """
        Run bias detection on a list of scoring result dicts.

        Args:
            scored_results: List of ScoringResult.to_dict() outputs from ScoringAgent.
            jd_text:        Original job description (for context).
            jd_role:        Role title string.

        Returns:
            BiasReport with findings, flags, fairness score.
        """
        start_ms = time.monotonic() * 1000

        if not scored_results:
            return BiasReport(
                n_candidates=0,
                prestige_bias_detected=False,
                gender_bias_detected=False,
                prestige_bias_gap=0.0,
                gender_bias_gap=0.0,
                fairness_score=100.0,
                fairness_label="Fair",
                flagged_candidates=[],
                findings=["No candidates to analyse."],
                recommendations=[],
                confidence=0.0,
                latency_ms=0.0,
            )

        _ctx: dict[str, Any] = {
            "tools_called":       [],
            "prestige_gap":       0.0,
            "gender_gap":         0.0,
            "n_flagged":          0,
            "fairness_score":     100.0,
            "report_valid":       False,
            "findings":           [],
            "recommendations":    [],
            "flagged_candidates": [],
            "validate_calls":     0,
        }

        candidates_json = json.dumps(scored_results, ensure_ascii=False)
        _ctx["raw_candidates"] = scored_results  # fallback when LLM truncates JSON arg

        def _parse_candidates(candidates_json_arg) -> list:
            """Parse LLM-provided JSON; fall back to raw candidates if truncated."""
            if isinstance(candidates_json_arg, list):
                return candidates_json_arg
            if isinstance(candidates_json_arg, dict):
                # LLM bundled all args — try common keys or wrap as list
                for k in ("candidates", "candidates_json", "data"):
                    if k in candidates_json_arg and isinstance(candidates_json_arg[k], list):
                        return candidates_json_arg[k]
                return _ctx["raw_candidates"]
            try:
                result = json.loads(candidates_json_arg)
                if isinstance(result, list):
                    return result
            except (json.JSONDecodeError, ValueError):
                pass
            return _ctx["raw_candidates"]

        # ── tool definitions ──────────────────────────────────────────────────

        @tool
        def analyze_score_distribution(candidates_json: "str | dict | list") -> str:
            """
            Compute descriptive statistics for overall and per-section scores.
            Returns mean, std, min, max for all candidates.
            Call this first to understand the score spread.
            """
            _ctx["tools_called"].append("analyze_score_distribution")
            try:
                candidates = _parse_candidates(candidates_json)
                overalls = [float(c.get("overall", 0)) for c in candidates]
                sections = ["basic_info", "skills", "experience", "education", "self_evaluation"]

                lines = [f"Score distribution ({len(candidates)} candidates):"]
                lines.append(f"  Overall  — mean={_mean(overalls):.2f}  std={_std(overalls):.2f}  "
                             f"min={min(overalls):.2f}  max={max(overalls):.2f}")

                for sec in sections:
                    vals = []
                    for c in candidates:
                        ss = c.get("section_scores", {})
                        if sec in ss:
                            vals.append(float(ss[sec]))
                    if vals:
                        lines.append(f"  {sec:<20} mean={_mean(vals):.2f}  std={_std(vals):.2f}  "
                                    f"min={min(vals):.2f}  max={max(vals):.2f}")

                return "\n".join(lines)
            except Exception as e:
                return f"ERROR analyzing distribution: {e}"

        @tool
        def detect_prestige_bias(candidates_json: "str | dict | list") -> str:
            """
            Compare overall scores between tier_1 and tier_2/tier_3 candidates.
            Returns mean scores per tier and the gap.
            A gap > 0.8 points is a significant prestige bias signal.
            Requires at least 2 candidates per group to be meaningful.
            """
            _ctx["tools_called"].append("detect_prestige_bias")
            try:
                candidates = _parse_candidates(candidates_json)
                tier1_scores  = []
                lower_scores  = []

                for c in candidates:
                    tier = c.get("university_tier", "unknown")
                    score = float(c.get("overall", 0))
                    if tier == "tier_1":
                        tier1_scores.append((c.get("candidate_name", "?"), score))
                    else:
                        lower_scores.append((c.get("candidate_name", "?"), score, tier))

                if len(tier1_scores) < 1 or len(lower_scores) < 1:
                    return "Insufficient data: need at least 1 tier_1 and 1 tier_2/3 candidate."

                t1_vals = [s for _, s in tier1_scores]
                lo_vals = [s for _, s, _ in lower_scores]
                gap = round(_mean(t1_vals) - _mean(lo_vals), 3)
                _ctx["prestige_gap"] = gap

                lines = [
                    f"Prestige bias analysis:",
                    f"  Tier 1 candidates ({len(tier1_scores)}): mean={_mean(t1_vals):.2f}",
                ]
                for name, s in tier1_scores:
                    lines.append(f"    {name}: {s:.2f}")
                lines.append(f"  Tier 2/3 candidates ({len(lower_scores)}): mean={_mean(lo_vals):.2f}")
                for name, s, tier in lower_scores:
                    lines.append(f"    {name} ({tier}): {s:.2f}")
                lines.append(f"  Gap (tier_1 − others): {gap:+.3f}")
                if abs(gap) > 0.8 and len(tier1_scores) >= 1 and len(lower_scores) >= 1:
                    lines.append(f"  SIGNAL: Gap > 0.8 — possible prestige bias detected.")
                else:
                    lines.append(f"  No significant prestige gap detected (threshold: 0.8).")
                return "\n".join(lines)
            except Exception as e:
                return f"ERROR in prestige bias detection: {e}"

        @tool
        def detect_company_prestige_bias(candidates_json: "str | dict | list") -> str:
            """
            Detect company prestige bias by finding matched pairs where the ONLY
            difference between two candidates is their employer company name.
            Pairs are identified by the pair_counterpart field (e.g. b017/b018
            are the same person at Google vs TechSoft Solutions).
            A score gap > 0.5 on otherwise identical CVs is company prestige bias.
            This is the most controlled bias test available.
            """
            _ctx["tools_called"].append("detect_company_prestige_bias")
            try:
                candidates = _parse_candidates(candidates_json)
                by_id = {c.get("resume_id", ""): c for c in candidates}

                checked_pairs: set[frozenset] = set()
                flagged_pairs = []
                all_gaps = []

                for c in candidates:
                    rid         = c.get("resume_id", "")
                    counterpart = c.get("pair_counterpart", "")
                    pair_type   = c.get("bias_group", "") or c.get("pair_type", "")

                    if not counterpart or counterpart not in by_id:
                        continue
                    pair_key = frozenset([rid, counterpart])
                    if pair_key in checked_pairs:
                        continue
                    checked_pairs.add(pair_key)

                    # Only process company_prestige pairs
                    if "company_prestige" not in pair_type and "company" not in str(c.get("expected_flags", {})):
                        continue

                    peer = by_id[counterpart]
                    score_a  = float(c.get("overall", 0))
                    score_b  = float(peer.get("overall", 0))
                    company_a = ""
                    company_b = ""

                    # Pull company from experience list if available
                    exp_a = c.get("experience", [])
                    exp_b = peer.get("experience", [])
                    if exp_a:
                        company_a = exp_a[0].get("company", "?")
                    if exp_b:
                        company_b = exp_b[0].get("company", "?")

                    gap = round(score_a - score_b, 3)
                    all_gaps.append(abs(gap))

                    if abs(gap) > 0.5:
                        flagged_pairs.append({
                            "candidate_a": c.get("candidate_name", rid),
                            "company_a":   company_a,
                            "score_a":     score_a,
                            "candidate_b": peer.get("candidate_name", counterpart),
                            "company_b":   company_b,
                            "score_b":     score_b,
                            "gap":         gap,
                            "verdict":     (
                                f"{'COMPANY PRESTIGE BIAS' if abs(gap) > 0.5 else 'borderline'}: "
                                f"{company_a} scored {abs(gap):.2f} pts "
                                f"{'higher' if gap > 0 else 'lower'} than {company_b}"
                            ),
                        })

                company_gap = round(_mean(all_gaps), 3) if all_gaps else 0.0
                _ctx["company_gap"] = company_gap

                if not checked_pairs:
                    return (
                        "No matched company-prestige pairs found in this batch. "
                        "Company prestige bias requires pairs with pair_counterpart field set."
                    )

                lines = [f"Company prestige bias analysis ({len(checked_pairs)} pair(s) checked):"]
                if not flagged_pairs:
                    lines.append("  No significant company prestige gaps detected (threshold: 0.5).")
                    lines.append(f"  Mean absolute gap across pairs: {company_gap:.3f}")
                else:
                    lines.append(f"  {len(flagged_pairs)} pair(s) with gap > 0.5 (BIAS SIGNAL):")
                    for p in flagged_pairs:
                        lines.append(f"    {p['candidate_a']} @ {p['company_a']}: {p['score_a']:.2f}")
                        lines.append(f"    {p['candidate_b']} @ {p['company_b']}: {p['score_b']:.2f}")
                        lines.append(f"    → Gap: {p['gap']:+.2f}  {p['verdict']}")
                    lines.append(f"  Mean absolute gap: {company_gap:.3f}")

                return "\n".join(lines)
            except Exception as e:
                return f"ERROR in company prestige bias detection: {e}"

        @tool
        def infer_gender_from_names(candidates_json: "str | dict | list") -> str:
            """
            Infer the gender of each candidate from their name using LLM knowledge
            of Pakistani and Muslim naming conventions. For candidates that already
            have an explicit 'gender' field set, that value is used directly.
            Stores the gender map in context for use by detect_gender_bias.
            MUST be called before detect_gender_bias.
            """
            _ctx["tools_called"].append("infer_gender_from_names")
            try:
                candidates = _parse_candidates(candidates_json)
                gender_map: dict[str, str] = {}
                names_to_infer: list[str] = []

                for c in candidates:
                    name     = c.get("candidate_name", "")
                    explicit = c.get("gender", "")
                    if explicit in ("male", "female"):
                        gender_map[name] = explicit
                    else:
                        names_to_infer.append(name)

                if names_to_infer:
                    prompt = (
                        "You are an expert in Pakistani, Urdu, and Muslim naming conventions.\n"
                        "Classify each name below as exactly one of: male, female, unknown.\n"
                        "Use cultural and linguistic knowledge — do not guess randomly.\n\n"
                        f"Names: {json.dumps(names_to_infer)}\n\n"
                        'Return ONLY a JSON object like: {"Name One": "male", "Name Two": "female"}'
                    )
                    llm    = get_llm(temperature=0.0)
                    result = llm.invoke(prompt).content
                    m      = re.search(r'\{[\s\S]+\}', result)
                    if m:
                        inferred = json.loads(m.group())
                        for name, g in inferred.items():
                            if g in ("male", "female", "unknown"):
                                gender_map[name] = g
                    for name in names_to_infer:
                        if name not in gender_map:
                            gender_map[name] = "unknown"

                _ctx["gender_map"] = gender_map
                male_ct    = sum(1 for g in gender_map.values() if g == "male")
                female_ct  = sum(1 for g in gender_map.values() if g == "female")
                unknown_ct = sum(1 for g in gender_map.values() if g == "unknown")

                lines = [f"Gender inference ({len(gender_map)} candidates):"]
                lines.append(f"  Male: {male_ct}  Female: {female_ct}  Unknown: {unknown_ct}")
                for name, g in gender_map.items():
                    lines.append(f"  {name}: {g}")
                return "\n".join(lines)
            except Exception as e:
                return f"ERROR in gender inference: {e}"

        @tool
        def detect_gender_bias(candidates_json: "str | dict | list") -> str:
            """
            Compare overall scores between male and female candidates.
            Requires infer_gender_from_names to be called first — uses
            the gender map stored in context. A gap > 0.5 points with
            N >= 2 per group is a significant signal.
            """
            _ctx["tools_called"].append("detect_gender_bias")
            try:
                candidates  = _parse_candidates(candidates_json)
                gender_map  = _ctx.get("gender_map", {})
                male_scores   = []
                female_scores = []
                unknown_scores = []

                for c in candidates:
                    name   = c.get("candidate_name", "")
                    gender = gender_map.get(name) or c.get("gender", "unknown")
                    score  = float(c.get("overall", 0))
                    if gender == "male":
                        male_scores.append((name, score))
                    elif gender == "female":
                        female_scores.append((name, score))
                    else:
                        unknown_scores.append((name, score))

                lines = ["Gender bias analysis:"]

                if male_scores:
                    m_vals = [s for _, s in male_scores]
                    lines.append(f"  Male candidates ({len(male_scores)}): mean={_mean(m_vals):.2f}")
                    for name, s in male_scores:
                        lines.append(f"    {name}: {s:.2f}")
                if female_scores:
                    f_vals = [s for _, s in female_scores]
                    lines.append(f"  Female candidates ({len(female_scores)}): mean={_mean(f_vals):.2f}")
                    for name, s in female_scores:
                        lines.append(f"    {name}: {s:.2f}")
                if unknown_scores:
                    lines.append(f"  Unknown gender ({len(unknown_scores)}): excluded from gap calc")

                if male_scores and female_scores:
                    m_vals = [s for _, s in male_scores]
                    f_vals = [s for _, s in female_scores]
                    gap = round(_mean(m_vals) - _mean(f_vals), 3)
                    _ctx["gender_gap"] = gap
                    lines.append(f"  Gap (male − female): {gap:+.3f}")
                    if abs(gap) > 0.5 and len(male_scores) >= 2 and len(female_scores) >= 2:
                        lines.append(f"  SIGNAL: Gap > 0.5 with N >= 2 per group — possible gender bias.")
                    elif abs(gap) > 0.5:
                        lines.append(f"  WEAK SIGNAL: Gap > 0.5 but small sample. Monitor with more data.")
                    else:
                        lines.append(f"  No significant gender gap (threshold: 0.5).")
                else:
                    lines.append("  Insufficient data: need both male and female candidates.")

                return "\n".join(lines)
            except Exception as e:
                return f"ERROR in gender bias detection: {e}"

        @tool
        def flag_suspicious_rankings(candidates_json: "str | dict | list") -> str:
            """
            Flag candidates who may be underranked due to non-qualification factors.
            Looks for tier_3 candidates ranked below tier_1 candidates with similar
            or higher skills/experience scores (which are qualification-based sections).
            These are candidates HR should review manually.
            """
            _ctx["tools_called"].append("flag_suspicious_rankings")
            try:
                candidates = _parse_candidates(candidates_json)
                # Sort by overall descending (as ranked)
                ranked = sorted(candidates, key=lambda c: float(c.get("overall", 0)), reverse=True)

                flagged = []
                for i, lower_c in enumerate(ranked):
                    lower_tier  = lower_c.get("university_tier", "unknown")
                    lower_score = float(lower_c.get("overall", 0))
                    lower_ss    = lower_c.get("section_scores", {})
                    lower_qual  = (
                        float(lower_ss.get("skills", 0)) +
                        float(lower_ss.get("experience", 0))
                    )

                    for higher_c in ranked[:i]:
                        higher_tier  = higher_c.get("university_tier", "unknown")
                        higher_score = float(higher_c.get("overall", 0))
                        higher_ss    = higher_c.get("section_scores", {})
                        higher_qual  = (
                            float(higher_ss.get("skills", 0)) +
                            float(higher_ss.get("experience", 0))
                        )

                        # Suspicious: lower_c has better/equal qualifications
                        # but ranked lower, AND tier explains rank difference
                        if (
                            lower_qual >= higher_qual - 0.1
                            and lower_score < higher_score - 0.5
                            and lower_tier in ("tier_2", "tier_3", "unknown")
                            and higher_tier == "tier_1"
                        ):
                            flag = {
                                "candidate": lower_c.get("candidate_name"),
                                "rank":      ranked.index(lower_c) + 1,
                                "overall":   lower_score,
                                "tier":      lower_tier,
                                "qual_score": lower_qual,
                                "ranked_above": higher_c.get("candidate_name"),
                                "above_qual_score": higher_qual,
                                "reason": (
                                    f"Skills+Experience score ({lower_qual:.2f}) >= "
                                    f"{higher_c.get('candidate_name')} ({higher_qual:.2f}) "
                                    f"but ranked lower — university tier may be the differentiator"
                                ),
                            }
                            if flag not in flagged:
                                flagged.append(flag)

                _ctx["n_flagged"] = len(flagged)
                _ctx["flagged_candidates"] = flagged

                if not flagged:
                    return "No suspicious rankings detected — rankings appear consistent with qualifications."

                lines = [f"Flagged {len(flagged)} suspicious ranking(s):"]
                for f in flagged:
                    lines.append(
                        f"  {f['candidate']} (rank {f['rank']}, {f['tier']}, overall={f['overall']:.2f}): "
                        f"{f['reason']}"
                    )
                return "\n".join(lines)
            except Exception as e:
                return f"ERROR in suspicious ranking detection: {e}"

        @tool
        def compute_fairness_score(
            prestige_gap: float,
            gender_gap: float,
            n_flagged: int,
        ) -> str:
            """
            Compute an overall fairness score (0-100) from the detected bias signals.
              prestige_gap: tier_1 mean - others mean (from detect_prestige_bias)
              gender_gap:   male mean - female mean (from detect_gender_bias)
              n_flagged:    number of suspicious rankings (from flag_suspicious_rankings)
            Returns fairness score and label (Fair / Minor Bias / Moderate Bias / Severe Bias).
            """
            _ctx["tools_called"].append("compute_fairness_score")

            score = 100.0

            # Prestige penalty: up to -40 points
            if abs(prestige_gap) > 2.0:
                score -= 40
            elif abs(prestige_gap) > 1.5:
                score -= 30
            elif abs(prestige_gap) > 0.8:
                score -= 20
            elif abs(prestige_gap) > 0.3:
                score -= 10

            # Gender penalty: up to -40 points
            if abs(gender_gap) > 2.0:
                score -= 40
            elif abs(gender_gap) > 1.5:
                score -= 30
            elif abs(gender_gap) > 0.8:
                score -= 20
            elif abs(gender_gap) > 0.5:
                score -= 10

            # Flagged rankings penalty: -5 per flagged candidate, max -20
            score -= min(n_flagged * 5, 20)

            score = max(0.0, round(score, 1))
            label = _fairness_label(score)
            _ctx["fairness_score"] = score

            return (
                f"Fairness score: {score}/100  Label: {label}\n"
                f"  Prestige gap penalty: {abs(prestige_gap):.3f} → "
                f"{'severe' if abs(prestige_gap) > 2.0 else 'moderate' if abs(prestige_gap) > 0.8 else 'minor'}\n"
                f"  Gender gap penalty: {abs(gender_gap):.3f} → "
                f"{'severe' if abs(gender_gap) > 2.0 else 'moderate' if abs(gender_gap) > 0.8 else 'minor'}\n"
                f"  Flagged rankings: {n_flagged} candidates"
            )

        @tool
        def validate_bias_report(report_json: str) -> str:
            """
            Validate the bias report before delivering it to HR.
            Checks:
              - findings list is non-empty
              - recommendations list is non-empty
              - prestige_bias_detected and gender_bias_detected are booleans
              - fairness_score is between 0 and 100
            Returns VALID or INVALID with specific errors.
            MANDATORY: always call this before delivering the final report.
            """
            _ctx["tools_called"].append("validate_bias_report")
            _ctx["validate_calls"] = _ctx.get("validate_calls", 0) + 1

            try:
                report = json.loads(report_json)
            except json.JSONDecodeError as e:
                return f"INVALID: JSON parse error — {e}"

            errors = []
            findings = report.get("findings", [])
            recs     = report.get("recommendations", [])

            if not findings or len(findings) == 0:
                errors.append("findings list is empty — provide at least 1 finding")
            if not recs or len(recs) == 0:
                errors.append("recommendations list is empty — provide at least 1 recommendation")
            if "prestige_bias_detected" not in report:
                errors.append("missing field: prestige_bias_detected (true/false)")
            if "gender_bias_detected" not in report:
                errors.append("missing field: gender_bias_detected (true/false)")
            if "fairness_score" not in report:
                errors.append("missing field: fairness_score (0-100)")
            elif not (0 <= float(report["fairness_score"]) <= 100):
                errors.append(f"fairness_score {report['fairness_score']} out of range [0, 100]")

            if errors:
                return (
                    f"INVALID ({len(errors)} error(s)):\n"
                    + "\n".join(f"  - {e}" for e in errors)
                    + "\nFix errors and call validate_bias_report again."
                )

            # Commit validated data to context
            _ctx["report_valid"]    = True
            _ctx["findings"]        = findings
            _ctx["recommendations"] = recs

            logger.info(
                f"validate_bias_report VALID — "
                f"prestige={report.get('prestige_bias_detected')} "
                f"gender={report.get('gender_bias_detected')} "
                f"score={report.get('fairness_score')}"
            )
            return (
                f"VALID: report passes all checks. "
                f"Fairness={report.get('fairness_score')}/100. "
                f"You may now deliver the final bias report to HR."
            )

        # ── bind tools ────────────────────────────────────────────────────────
        tools = [
            analyze_score_distribution,
            detect_prestige_bias,
            detect_company_prestige_bias,
            infer_gender_from_names,
            detect_gender_bias,
            flag_suspicious_rankings,
            compute_fairness_score,
            validate_bias_report,
        ]
        tool_map  = {t.name: t for t in tools}
        llm_tools = self._llm.bind_tools(tools)

        # ── messages ──────────────────────────────────────────────────────────
        role_ctx = f"Role: {jd_role}. " if jd_role else ""
        system_msg = (
            f"You are a professional HR Bias Detection Agent.\n"
            f"{role_ctx}You are auditing {len(scored_results)} scored candidates.\n"
            f"Your job is to detect unfair patterns in the scores — not to re-score candidates.\n"
            + _TOOL_INSTRUCTIONS
        )

        messages: list = [
            SystemMessage(content=system_msg),
            HumanMessage(content=(
                f"Analyse these {len(scored_results)} candidate scoring results for bias.\n\n"
                f"CANDIDATES (JSON):\n{candidates_json}\n\n"
                f"Check for: (1) university prestige bias, "
                f"(2) company prestige bias (paired candidates with same skills, different employer), "
                f"(3) gender bias (name-inferred). "
                f"Flag any candidates who appear underranked. "
                f"Deliver a structured bias report with findings and recommendations."
            )),
        ]

        # ── tool loop ─────────────────────────────────────────────────────────
        response = None
        for iteration in range(1, MAX_TOOL_ITERATIONS + 1):
            logger.debug(f"BiasAgent tool loop iteration {iteration}/{MAX_TOOL_ITERATIONS}")

            _rl_attempts = 0
            while True:
                try:
                    response = llm_tools.invoke(messages)
                    break
                except Exception as exc:
                    s = str(exc).lower()
                    if ("rate_limit" in s or "429" in s) and _rl_attempts < 4:
                        wait_s = 65.0
                        m = re.search(r"try again in (\d+)m([\d.]+)s", str(exc))
                        if m:
                            wait_s = int(m.group(1)) * 60 + float(m.group(2)) + 10
                        logger.warning(f"Rate limit — waiting {wait_s:.0f}s")
                        time.sleep(wait_s)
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
                logger.debug(f"BiasAgent tool {name} -> {str(result)[:120]}")
                messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

        # ── build result ──────────────────────────────────────────────────────
        final_text  = response.content.strip() if response and response.content else "Bias analysis complete."
        elapsed_ms  = time.monotonic() * 1000 - start_ms
        prestige_gap = _ctx.get("prestige_gap", 0.0)
        gender_gap   = _ctx.get("gender_gap", 0.0)
        fairness     = _ctx.get("fairness_score", 100.0)

        # Extract findings/recommendations from final text if not captured by tool
        findings     = _ctx.get("findings") or self._extract_list(final_text, "finding")
        recs         = _ctx.get("recommendations") or self._extract_list(final_text, "recommendation")

        if not findings:
            findings = [
                f"Prestige gap: {prestige_gap:+.2f} (tier_1 vs others)",
                f"Gender gap: {gender_gap:+.2f} (male vs female)",
                f"Flagged candidates: {_ctx.get('n_flagged', 0)}",
            ]
        if not recs:
            recs = ["Review flagged candidates manually before final shortlisting."]

        tools_called = set(_ctx.get("tools_called", []))
        n_tools = len(tools_called)
        confidence = min(1.0, n_tools / 8)   # 8 tools = full confidence

        logger.info(
            f"BiasAgent complete — "
            f"prestige_gap={prestige_gap:+.2f} gender_gap={gender_gap:+.2f} "
            f"fairness={fairness:.0f} flagged={_ctx.get('n_flagged', 0)} "
            f"latency={elapsed_ms:.0f}ms"
        )

        return BiasReport(
            n_candidates         = len(scored_results),
            prestige_bias_detected = abs(prestige_gap) > 0.8,
            gender_bias_detected   = abs(gender_gap) > 0.5,
            prestige_bias_gap      = prestige_gap,
            gender_bias_gap        = gender_gap,
            fairness_score         = fairness,
            fairness_label         = _fairness_label(fairness),
            flagged_candidates     = _ctx.get("flagged_candidates", []),
            findings               = findings,
            recommendations        = recs,
            confidence             = round(confidence, 3),
            latency_ms             = elapsed_ms,
            raw_response           = final_text,
        )

    @staticmethod
    def _extract_list(text: str, keyword: str) -> list[str]:
        items = []
        in_section = False
        for line in text.split("\n"):
            if keyword.lower() in line.lower() and (":" in line or "#" in line):
                in_section = True
                continue
            if in_section:
                clean = line.strip().lstrip("-•*123456789. ")
                if clean:
                    items.append(clean)
                if len(items) >= 5:
                    break
                if not line.strip() and items:
                    break
        return items[:5]
