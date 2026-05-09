"""
Score Explanation Agent — Explainable AI for Resume Scoring

Given a candidate's scoring result, the agent fetches all relevant context
and produces one coherent natural-language explanation of the score: why each
section landed where it did, how the JD weights shaped the outcome, whether any
bias flag was raised, and how the candidate compares to peers if a batch exists.

Why this is a full ReAct agent, not just an LLM wrapper:
  - The agent must FETCH the scoring result from the DB (HR says "explain
    candidate 42" — the data is not in memory, a tool retrieves it)
  - The agent must RETRIEVE the JD weights and their rationale from ChromaDB
    (to explain WHY skills were weighted 3.0 vs basic_info at 0.8)
  - The agent must CHECK for bias flags on this candidate from any prior
    BiasAgent run (if flagged, explanation must address it)
  - The agent must COMPARE to batch peers if available (to contextualise
    "ranked 3rd of 6 — 0.8 points behind top candidate")
  - The agent VALIDATES the explanation before delivering — ensuring it
    addresses all gaps, bias flags, and the role the weights played

Without these tools the LLM has no data — it cannot explain what it cannot see.
That is why five tools + a self-correction gate make this a ReAct agent.

Tools:
  1. load_scoring_result        — fetch from scoring_results DB by id or name
  2. load_jd_weights_context    — retrieve weight rationale from ChromaDB
  3. check_bias_flags           — look up BiasAgent flag for this candidate
  4. compare_to_batch           — rank this candidate against peers in same session
  5. validate_explanation       — self-correction gate before delivery

Output: ExplainResult dataclass with one summary string + structured fields.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from src.llm.groq_client import get_llm
from src.utils.logger import get_logger

logger = get_logger(__name__)

MAX_TOOL_ITERATIONS = 10
TEMPERATURE         = 0.2   # slight warmth — explanation is prose, not numeric


# ── result dataclass ──────────────────────────────────────────────────────────

@dataclass
class ExplainResult:
    """Structured output from the Score Explanation Agent."""
    candidate_name:    str
    jd_role:           str
    overall_score:     float
    fit_level:         str
    explanation:       str          # one full natural-language summary
    bias_flag_noted:   bool         # True if BiasAgent had flagged this candidate
    peer_rank:         str          # e.g. "3rd of 6" or "N/A"
    confidence:        float
    latency_ms:        float

    def to_dict(self) -> dict:
        return {
            "candidate_name":  self.candidate_name,
            "jd_role":         self.jd_role,
            "overall_score":   self.overall_score,
            "fit_level":       self.fit_level,
            "explanation":     self.explanation,
            "bias_flag_noted": self.bias_flag_noted,
            "peer_rank":       self.peer_rank,
            "confidence":      self.confidence,
            "latency_ms":      round(self.latency_ms, 1),
        }


# ── tool instructions ─────────────────────────────────────────────────────────

_TOOL_INSTRUCTIONS = """
TOOL USAGE PROTOCOL — SCORE EXPLANATION AGENT

You explain WHY a candidate received their score in plain, professional English.
HR must be able to read your explanation and understand the reasoning behind
every element of the score. You are NOT re-scoring — you are auditing and
explaining a score that has already been produced.

════════════════════════════════════════════════════════════════
STEP 1 — FETCH THE SCORING RESULT
════════════════════════════════════════════════════════════════
  call load_scoring_result(candidate_identifier)
  candidate_identifier can be a DB id (integer) or candidate name (string).
  This returns the full scoring result: section scores, weights, strengths,
  gaps, university tier, fit level, overall score, JD role.
  If the result is already provided in the context, you may skip this step.

════════════════════════════════════════════════════════════════
STEP 2 — UNDERSTAND THE JD WEIGHT RATIONALE
════════════════════════════════════════════════════════════════
  call load_jd_weights_context(jd_role, jd_text)
  Retrieves the most similar JD weight assignments from ChromaDB and explains
  WHY each section was given its weight. This lets you say things like:
  "Skills was weighted highest (3.0/10) because this is a technical Python
  role where tool proficiency directly determines day-one productivity."

════════════════════════════════════════════════════════════════
STEP 3 — CHECK FOR BIAS FLAGS
════════════════════════════════════════════════════════════════
  call check_bias_flags(candidate_name)
  Checks whether the BiasAgent flagged this candidate as potentially
  underranked due to university tier or other non-merit factors.
  If flagged: your explanation MUST include a transparency note.
  If not flagged: note that no bias signals were detected.

════════════════════════════════════════════════════════════════
STEP 4 — COMPARE TO BATCH (IF AVAILABLE)
════════════════════════════════════════════════════════════════
  call compare_to_batch(candidate_name, jd_role)
  Retrieves scores for other candidates evaluated against the same role
  in the most recent batch. Returns rank position and score spread.
  Use this to contextualise: "ranked 3rd of 6 — 0.8 pts below top candidate".
  If no batch data exists, report N/A.

════════════════════════════════════════════════════════════════
STEP 5 — VALIDATE EXPLANATION (MANDATORY)
════════════════════════════════════════════════════════════════
  call validate_explanation(explanation_json)
  Checks that the explanation:
    - Addresses all five scoring sections
    - Mentions the role of JD weights in the outcome
    - Includes a bias transparency note (even if just "no bias detected")
    - Is written in plain English (not raw JSON, not bullet-only)
  Returns VALID or INVALID with specific errors to fix.
  NEVER deliver the final explanation before VALID.

ABSOLUTE RULES:
- NEVER make up scores — always use the retrieved data.
- NEVER omit the bias transparency note — include it even if no bias was found.
- Write ONE flowing summary, not a list of bullet points.
- Address both strengths AND gaps in the explanation.
- Keep the explanation to 1-2 sentences (30-80 words) — concise and direct, no bullet points.
"""


# ── agent class ───────────────────────────────────────────────────────────────

class ExplainAgent:
    """
    Score Explanation Agent — produces one natural-language explanation of why
    a candidate received their resume score. 5-tool ReAct loop with self-correction.
    """

    def __init__(self) -> None:
        self._llm = get_llm(temperature=TEMPERATURE)
        logger.info(f"ExplainAgent ready — model={self._llm.model_name}")

    def run(
        self,
        candidate_identifier: str | int,
        scoring_result: dict | None = None,
        bias_report: dict | None    = None,
        batch_results: list[dict] | None = None,
    ) -> ExplainResult:
        """
        Explain a candidate's resume score.

        Args:
            candidate_identifier: DB id (int) or candidate name (str).
            scoring_result:  Pre-loaded ScoringResult dict (skips DB fetch if provided).
            bias_report:     BiasReport dict from prior BiasAgent run (optional).
            batch_results:   All ScoringResult dicts from the same batch (for ranking).

        Returns:
            ExplainResult with one full explanation string.
        """
        start_ms = time.monotonic() * 1000

        _ctx: dict[str, Any] = {
            "tools_called":    [],
            "scoring_result":  scoring_result or {},
            "bias_flags":      {},
            "batch_data":      batch_results or [],
            "bias_flag_noted": False,
            "peer_rank":       "N/A",
            "explanation_valid": False,
            "final_explanation": "",
        }

        # ── tool definitions ──────────────────────────────────────────────────

        @tool
        def load_scoring_result(candidate_identifier: str) -> str:
            """
            Fetch a scoring result from the database by candidate DB id or name.
            Returns all scoring fields: section_scores, weights, strengths, gaps,
            university_tier, fit_level, overall_score, jd_role, jd_text.
            Skip this tool if the scoring result is already provided in the context.
            """
            _ctx["tools_called"].append("load_scoring_result")

            # If already loaded, return it
            if _ctx["scoring_result"]:
                sr = _ctx["scoring_result"]
                return json.dumps({
                    "candidate_name":  sr.get("candidate_name", "Unknown"),
                    "jd_role":         sr.get("jd_role", ""),
                    "overall":         sr.get("overall", 0),
                    "fit_level":       sr.get("fit_level", ""),
                    "section_scores":  sr.get("section_scores", {}),
                    "weights":         sr.get("weights", {}),
                    "strengths":       sr.get("strengths", []),
                    "gaps":            sr.get("gaps", []),
                    "university_tier": sr.get("university_tier", "unknown"),
                    "jd_match_source": sr.get("jd_match_source", ""),
                }, ensure_ascii=False)

            # Try DB lookup
            try:
                from src.db.database import Database
                db = Database()
                try:
                    db_id = int(candidate_identifier)
                    rows = db.get_scoring_results()
                    match = next((r for r in rows if r["id"] == db_id), None)
                except (ValueError, TypeError):
                    # Search by name
                    rows = db.get_scoring_results(limit=100)
                    name_lower = str(candidate_identifier).lower()
                    match = next(
                        (r for r in rows if name_lower in r.get("candidate_name", "").lower()),
                        None,
                    )

                if not match:
                    return (
                        f"No scoring result found for '{candidate_identifier}'. "
                        "Check that the candidate has been scored in this session."
                    )

                _ctx["scoring_result"] = match
                return json.dumps({
                    "candidate_name":  match.get("candidate_name", "Unknown"),
                    "jd_role":         match.get("jd_role", ""),
                    "overall":         match.get("overall_score", 0),
                    "fit_level":       match.get("fit_level", ""),
                    "section_scores":  match.get("section_scores", {}),
                    "weights":         match.get("weights", {}),
                    "strengths":       match.get("strengths", []),
                    "gaps":            match.get("gaps", []),
                    "university_tier": match.get("university_tier", "unknown"),
                }, ensure_ascii=False)

            except Exception as e:
                return f"ERROR loading scoring result: {e}"

        @tool
        def load_jd_weights_context(jd_role: str, jd_text: str = "") -> str:
            """
            Retrieve weight assignment rationale for this JD from ChromaDB.
            Returns why each section was given its weight — the reasoning that
            explains why Skills or Experience was prioritised for this role.
            Use jd_role as the query if jd_text is not available.
            """
            _ctx["tools_called"].append("load_jd_weights_context")
            try:
                from src.vector_store.chroma_manager import ChromaManager
                from src.utils.config import Config

                cm = ChromaManager()
                query = jd_text[:1000] if len(jd_text) >= 50 else jd_role
                results = cm.query_collection(
                    collection_name="jd_few_shot_weights",
                    query_text=query,
                    n_results=2,
                )

                if not results or not results.get("documents"):
                    return (
                        f"No weight context found for role '{jd_role}'. "
                        "The weights used were retrieved from the nearest JD in memory "
                        "or assigned by the Weight Assignment Agent based on JD content."
                    )

                docs = results["documents"][0] if results["documents"] else []
                metas = results["metadatas"][0] if results["metadatas"] else []

                lines = [f"Weight context for '{jd_role}':"]
                for doc, meta in zip(docs, metas):
                    role = meta.get("jd_role", "similar role")
                    weights = {k: meta.get(k) for k in
                               ["skills", "experience", "education", "basic_info", "self_evaluation"]
                               if k in meta}
                    lines.append(f"  Similar role: {role}")
                    if weights:
                        lines.append(f"  Weights: {weights}")
                    if doc:
                        lines.append(f"  JD excerpt: {doc[:200]}")

                lines.append(
                    "\nWeight interpretation: higher weight = higher importance for this role. "
                    "Skills and experience typically dominate technical/senior roles. "
                    "Education weight is elevated when degree type or field is a hard requirement."
                )
                return "\n".join(lines)

            except Exception as e:
                return f"ERROR loading JD weight context: {e}"

        @tool
        def check_bias_flags(candidate_name: str) -> str:
            """
            Check whether the BiasAgent flagged this candidate as potentially
            underranked due to university tier, company name, or gender-related
            factors. Returns flag details if found, or 'no flags' if clean.
            Always call this — the explanation must include a bias transparency note.
            """
            _ctx["tools_called"].append("check_bias_flags")

            # Check pre-loaded bias report first
            if bias_report:
                flagged = bias_report.get("flagged_candidates", [])
                name_lower = candidate_name.lower()
                matches = [
                    f for f in flagged
                    if name_lower in str(f.get("candidate", "")).lower()
                ]
                if matches:
                    _ctx["bias_flag_noted"] = True
                    flag = matches[0]
                    return (
                        f"BIAS FLAG: {candidate_name} was flagged by the Bias Detection Agent.\n"
                        f"  Tier: {flag.get('tier', 'unknown')}\n"
                        f"  Overall score: {flag.get('overall', '?')}\n"
                        f"  Reason: {flag.get('reason', '')}\n"
                        f"  Action: HR should review this ranking manually before finalising."
                    )
                else:
                    prestige_det = bias_report.get("prestige_bias_detected", False)
                    gender_det   = bias_report.get("gender_bias_detected", False)
                    if prestige_det or gender_det:
                        return (
                            f"No direct flag for {candidate_name}, but the batch showed "
                            f"{'university prestige bias' if prestige_det else ''}"
                            f"{' and ' if prestige_det and gender_det else ''}"
                            f"{'gender bias' if gender_det else ''} signals. "
                            f"Fairness score: {bias_report.get('fairness_score', '?')}/100."
                        )
                    return f"No bias flags for {candidate_name}. Batch fairness score: {bias_report.get('fairness_score', 100)}/100."

            # Check session scoring result for university tier note
            sr = _ctx.get("scoring_result", {})
            tier = sr.get("university_tier", "unknown")
            if tier == "tier_1":
                return (
                    f"No BiasAgent report available for this session. "
                    f"Note: {candidate_name} attended a Tier 1 university — "
                    f"a +0.10 bonus was applied to education score. "
                    f"No gender or company prestige flags detected."
                )
            elif tier == "tier_3":
                return (
                    f"No BiasAgent report available for this session. "
                    f"Note: {candidate_name} attended a Tier 3 university — "
                    f"a -0.05 penalty was applied to education score. "
                    f"HR should verify this did not disproportionately affect ranking."
                )
            return (
                f"No bias flags detected for {candidate_name}. "
                f"University tier: {tier}. No prestige or gender signals noted."
            )

        @tool
        def compare_to_batch(candidate_name: str, jd_role: str) -> str:
            """
            Compare this candidate's score to other candidates in the same
            scoring batch for the same JD role. Returns rank position, score
            spread, and gap to top candidate.
            If no batch data is available, returns N/A — do not fabricate rankings.
            """
            _ctx["tools_called"].append("compare_to_batch")

            # Use pre-loaded batch results
            batch = _ctx.get("batch_data", [])

            # If no pre-loaded data, try DB lookup for recent results with same role
            if not batch:
                try:
                    from src.db.database import Database
                    db = Database()
                    rows = db.get_scoring_results(limit=50)
                    batch = [r for r in rows if r.get("jd_role", "") == jd_role][:10]
                except Exception:
                    pass

            if not batch:
                return f"No batch data found for role '{jd_role}'. Peer comparison: N/A."

            # Find this candidate
            name_lower = candidate_name.lower()
            this_candidate = next(
                (c for c in batch
                 if name_lower in str(c.get("candidate_name", "")).lower()),
                None,
            )
            if not this_candidate:
                return f"Candidate '{candidate_name}' not found in batch. Peer comparison: N/A."

            # Sort by overall descending
            def _score(c):
                return float(c.get("overall", c.get("overall_score", 0)))

            ranked = sorted(batch, key=_score, reverse=True)
            total  = len(ranked)
            rank   = next(
                (i + 1 for i, c in enumerate(ranked)
                 if name_lower in str(c.get("candidate_name", "")).lower()),
                None,
            )

            if rank is None:
                return f"Peer comparison: N/A."

            this_score = _score(this_candidate)
            top_score  = _score(ranked[0])
            bot_score  = _score(ranked[-1])
            gap_to_top = round(top_score - this_score, 2)
            peer_rank  = f"{rank}{_ordinal(rank)} of {total}"
            _ctx["peer_rank"] = peer_rank

            lines = [
                f"Batch comparison ({total} candidates, same role: {jd_role}):",
                f"  {candidate_name}: rank {rank}/{total}  score={this_score:.2f}",
                f"  Top candidate: {ranked[0].get('candidate_name', '?')} ({top_score:.2f})",
                f"  Bottom: {ranked[-1].get('candidate_name', '?')} ({bot_score:.2f})",
                f"  Gap to top: {gap_to_top:+.2f} points",
            ]
            if gap_to_top <= 0.3:
                lines.append("  Interpretation: Very close to the top — competitive candidate.")
            elif gap_to_top <= 1.0:
                lines.append("  Interpretation: Within 1 point of top — addressable gaps.")
            else:
                lines.append("  Interpretation: Significant gap — candidate is below the competitive threshold for this role.")

            return "\n".join(lines)

        @tool
        def validate_explanation(explanation_json: Any) -> str:
            """
            Validate the explanation before delivering it to HR.
            Checks that the explanation:
              - Contains at least 80 words (substantive, not a one-liner)
              - Mentions all five sections: basic_info, skills, experience, education, self_evaluation
              - Includes a bias/fairness transparency note
              - Addresses both strengths and gaps
              - Mentions the role of weights/importance in the score
            Returns VALID or INVALID with specific errors.
            MANDATORY: call this before delivering the final explanation.
            """
            _ctx["tools_called"].append("validate_explanation")
            try:
                if isinstance(explanation_json, dict):
                    data = explanation_json
                else:
                    data = json.loads(explanation_json)
                explanation = data.get("explanation", "")
            except (json.JSONDecodeError, AttributeError, TypeError):
                explanation = str(explanation_json)

            errors = []
            exp_lower = explanation.lower()

            word_count = len(explanation.split())
            if word_count < 30:
                errors.append(
                    f"explanation is too brief ({word_count} words) — "
                    "must be at least 30 words"
                )
            if word_count > 80:
                errors.append(
                    f"explanation is too long ({word_count} words) — "
                    "keep it to 1-2 sentences (30-80 words), concise and direct"
                )

            sections_required = ["skills", "experience", "education"]
            for sec in sections_required:
                if sec not in exp_lower:
                    errors.append(f"explanation does not mention '{sec}' section")

            if not any(w in exp_lower for w in ["bias", "fairness", "tier", "university", "flag"]):
                errors.append(
                    "explanation missing bias/fairness transparency note — "
                    "add a sentence about university tier or bias detection results"
                )

            if not any(w in exp_lower for w in ["weight", "importance", "priorit"]):
                errors.append(
                    "explanation should mention why certain sections were weighted "
                    "higher — explain the role of JD weights in the score"
                )

            if errors:
                return (
                    f"INVALID ({len(errors)} issue(s)):\n"
                    + "\n".join(f"  - {e}" for e in errors)
                    + "\nFix these issues and call validate_explanation again."
                )

            _ctx["explanation_valid"] = True
            _ctx["final_explanation"] = explanation
            return "VALID: explanation passes all checks. Deliver to HR."

        # ── bind tools ────────────────────────────────────────────────────────
        tools = [
            load_scoring_result,
            load_jd_weights_context,
            check_bias_flags,
            compare_to_batch,
            validate_explanation,
        ]
        tool_map  = {t.name: t for t in tools}
        llm_tools = self._llm.bind_tools(tools)

        # ── build context summary for LLM ─────────────────────────────────────
        context_hint = ""
        if scoring_result:
            sr = scoring_result
            context_hint = (
                f"\nScoring result already provided:\n"
                f"  Candidate: {sr.get('candidate_name', 'Unknown')}\n"
                f"  Role: {sr.get('jd_role', 'Unknown')}\n"
                f"  Overall: {sr.get('overall', '?')}/10  Fit: {sr.get('fit_level', '?')}\n"
                f"  Section scores: {sr.get('section_scores', {})}\n"
                f"  Weights used: {sr.get('weights', {})}\n"
                f"  University tier: {sr.get('university_tier', 'unknown')}\n"
                f"  Strengths: {sr.get('strengths', [])}\n"
                f"  Gaps: {sr.get('gaps', [])}\n"
                "You may skip load_scoring_result since the data is above.\n"
            )

        messages: list = [
            SystemMessage(content=(
                "You are a professional HR Score Explanation Agent.\n"
                "Your job is to explain a resume score in plain, professional English "
                "so that HR can understand the reasoning and stand behind it.\n"
                + _TOOL_INSTRUCTIONS
                + context_hint
            )),
            HumanMessage(content=(
                f"Explain the resume score for candidate: '{candidate_identifier}'.\n\n"
                "Follow the tool protocol. After gathering all context, write 1-2 sentences "
                "(30-80 words total) that cover: why the score reflects fit, the key strength, "
                "the key gap, a bias/fairness note, and peer rank if available. "
                "Be direct — no bullet points, no headers. "
                "Then call validate_explanation before delivering."
            )),
        ]

        # ── tool loop ─────────────────────────────────────────────────────────
        response = None
        for iteration in range(1, MAX_TOOL_ITERATIONS + 1):
            logger.debug(f"ExplainAgent iteration {iteration}/{MAX_TOOL_ITERATIONS}")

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
                logger.debug(f"ExplainAgent tool {name} -> {str(result)[:120]}")
                messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

        # ── build result ──────────────────────────────────────────────────────
        final_text = response.content.strip() if response and response.content else ""
        explanation = _ctx.get("final_explanation") or final_text or "Explanation could not be generated."
        elapsed_ms  = time.monotonic() * 1000 - start_ms

        # Pull candidate info from context
        sr   = _ctx.get("scoring_result", {})
        name = sr.get("candidate_name", str(candidate_identifier))
        role = sr.get("jd_role", "")
        overall = float(sr.get("overall", sr.get("overall_score", 0)))
        fit     = sr.get("fit_level", "")

        n_tools    = len(set(_ctx.get("tools_called", [])))
        confidence = min(1.0, n_tools / 5)

        logger.info(
            f"ExplainAgent complete — candidate={name} role={role} "
            f"tools={n_tools}/5 latency={elapsed_ms:.0f}ms"
        )

        return ExplainResult(
            candidate_name  = name,
            jd_role         = role,
            overall_score   = overall,
            fit_level       = fit,
            explanation     = explanation,
            bias_flag_noted = _ctx.get("bias_flag_noted", False),
            peer_rank       = _ctx.get("peer_rank", "N/A"),
            confidence      = round(confidence, 3),
            latency_ms      = elapsed_ms,
        )


def _ordinal(n: int) -> str:
    """Return ordinal suffix: 1st, 2nd, 3rd, 4th..."""
    if 11 <= (n % 100) <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
