"""
Correction node — handles HR_CORRECT_WEIGHTS and HR_CORRECT_SCORES intents.

Flow:
  1. Read last_hr_action from state (set by chat.py after scoring/weight runs)
  2. Validate correction is allowed given what the last action was
  3. Use LLM to extract corrected values from HR's free-text message
  4. Validate extracted values (sum, bounds)
  5. Write to DB + ChromaDB via existing db methods

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from src.db.database import db
from src.graph.permissions import Intent
from src.graph.state import AgentState
from src.llm.groq_client import get_llm
from src.vector_store.chroma_manager import ChromaManager
from src.utils.logger import get_logger

logger = get_logger(__name__)

SECTIONS = ["basic_info", "skills", "experience", "education", "self_evaluation"]

_chroma: ChromaManager | None = None


def _get_chroma() -> ChromaManager:
    global _chroma
    if _chroma is None:
        _chroma = ChromaManager()
    return _chroma


# ── LLM extraction helpers ────────────────────────────────────────────────────

_WEIGHT_EXTRACTION_SYSTEM = """
You are a data extraction assistant. HR has given a free-text message asking to correct
section weights for a job description scoring system.

The 5 sections are: basic_info, skills, experience, education, self_evaluation.

Extract ONLY the sections HR explicitly mentioned changing. Return a JSON object with
ONLY those keys and their new numeric values. Do not invent values for sections not mentioned.

Example input: "experience should be 4.0 and skills 3.0"
Example output: {"experience": 4.0, "skills": 3.0}

Return ONLY valid JSON. No prose, no markdown fences.
"""

_SCORE_EXTRACTION_SYSTEM = """
You are a data extraction assistant. HR has given a free-text message asking to correct
section scores for a candidate in a resume scoring system.

The 5 sections are: basic_info, skills, experience, education, self_evaluation.

Extract:
1. "candidate_name": the candidate name mentioned, or null if not mentioned
2. "corrections": a JSON object with ONLY the sections HR explicitly mentioned changing

Return ONLY this JSON structure. No prose, no markdown fences.
Example: {"candidate_name": "Ali Hassan", "corrections": {"experience": 3.2, "skills": 2.5}}
"""


def _extract_weight_corrections(message: str, current_weights: dict) -> dict | None:
    """Use LLM to extract which weights HR wants to change."""
    llm = get_llm(temperature=0.0)
    user_msg = (
        f"Current weights: {json.dumps(current_weights)}\n\n"
        f"HR message: {message}"
    )
    try:
        resp = llm.invoke([
            SystemMessage(content=_WEIGHT_EXTRACTION_SYSTEM),
            HumanMessage(content=user_msg),
        ])
        raw = resp.content.strip()
        # strip markdown fences if present
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
        return json.loads(raw)
    except Exception as e:
        logger.error(f"Weight correction extraction failed: {e}")
        return None


def _extract_score_corrections(message: str, current_scores: dict, candidates: list[dict]) -> dict | None:
    """Use LLM to extract which scores HR wants to change and for which candidate."""
    llm = get_llm(temperature=0.0)
    candidate_names = [c["name"] for c in candidates]
    user_msg = (
        f"Candidates in this session: {candidate_names}\n"
        f"Current scores (first candidate if single): {json.dumps(current_scores)}\n\n"
        f"HR message: {message}"
    )
    try:
        resp = llm.invoke([
            SystemMessage(content=_SCORE_EXTRACTION_SYSTEM),
            HumanMessage(content=user_msg),
        ])
        raw = resp.content.strip()
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
        return json.loads(raw)
    except Exception as e:
        logger.error(f"Score correction extraction failed: {e}")
        return None


# ── fit level helper ──────────────────────────────────────────────────────────

def _fit_level(overall: float) -> str:
    if overall >= 8.5:  return "Excellent Fit"
    if overall >= 7.0:  return "Good Fit"
    if overall >= 5.0:  return "Moderate Fit"
    if overall >= 3.0:  return "Weak Fit"
    return "Poor Fit"


# ── main node ─────────────────────────────────────────────────────────────────

def run(state: AgentState) -> AgentState:
    intent   = state.get("intent", "")
    message  = state.get("raw_input", "")
    user_id  = state.get("user_id", 1)
    last     = state.get("last_hr_action")

    if not last:
        return {
            **state,
            "response": (
                "No recent scoring or weight assignment found in this session. "
                "Please run a JD weight assignment or resume scoring first, "
                "then ask to correct the results."
            ),
        }

    action_type = last.get("type", "")

    # ── WEIGHT CORRECTION ─────────────────────────────────────────────────────
    if intent == Intent.HR_CORRECT_WEIGHTS:

        if action_type == "scoring_without_jd":
            return {
                **state,
                "response": (
                    "Weight correction is not available for this session. "
                    "No JD was provided — standard domain weights were used automatically. "
                    "To correct weights, run a scoring session with a JD attached, "
                    "or use **Assign JD Weights** to analyse a JD directly."
                ),
            }

        current_weights = last.get("weights", {})
        if not current_weights:
            return {**state, "response": "Could not find weights from the last session."}

        corrections = _extract_weight_corrections(message, current_weights)
        if not corrections:
            return {
                **state,
                "response": (
                    "I could not extract specific weight values from your message. "
                    "Please be explicit, e.g.: _\"experience should be 4.0, skills 3.0\"_"
                ),
            }

        # Validate extracted keys are valid sections
        invalid = [k for k in corrections if k not in SECTIONS]
        if invalid:
            return {
                **state,
                "response": f"Unknown section(s): {invalid}. Valid sections: {SECTIONS}",
            }

        # Validate values are positive numbers
        for sec, val in corrections.items():
            if not isinstance(val, (int, float)) or val < 0:
                return {
                    **state,
                    "response": f"Invalid value for {sec}: {val}. Must be a positive number.",
                }

        # Merge corrections into current weights
        merged = {**current_weights, **corrections}

        # Warn if sum drifts too far from 10
        total = sum(merged.values())
        sum_note = ""
        if abs(total - 10.0) > 0.5:
            sum_note = (
                f"\n\n⚠️ _Note: corrected weights sum to **{total:.2f}** (expected ~10.0). "
                f"Consider adjusting other sections to balance._"
            )

        # Store to DB
        try:
            db.add_weight_feedback(
                role_title=last.get("jd_role", "Unknown"),
                domain=last.get("domain", ""),
                original_weights=current_weights,
                corrected_weights=merged,
                correction_notes=message,
                corrected_by=user_id,
            )
            # flush to ChromaDB immediately
            from src.agents.weight_assign_agent import flush_weight_feedback
            written = flush_weight_feedback()
            logger.info(f"correction_node: weight feedback flushed — {written} doc(s) embedded")
        except Exception as e:
            logger.error(f"Weight feedback store failed: {e}")
            return {
                **state,
                "response": f"Failed to save weight correction: {e}",
            }

        # Update last_hr_action with corrected weights for further corrections this session
        updated_action = {**last, "weights": merged}

        # Format response
        rows = "\n".join(
            f"| {s.replace('_', ' ').title()} | {current_weights.get(s, '?')} → **{merged[s]}** |"
            if s in corrections else
            f"| {s.replace('_', ' ').title()} | {merged[s]} |"
            for s in SECTIONS
        )

        response = (
            f"**Weight Correction Saved** ✅\n\n"
            f"| Section | Weight |\n"
            f"|---|---|\n"
            f"{rows}\n"
            f"| **Total** | **{total:.2f}** |\n"
            f"\nThis correction has been saved as a learning example and will influence "
            f"future JD weight assignments for similar roles.{sum_note}"
        )

        return {**state, "response": response, "last_hr_action": updated_action}

    # ── SCORE CORRECTION ──────────────────────────────────────────────────────
    if intent == Intent.HR_CORRECT_SCORES:

        if action_type not in ("scoring_with_jd", "scoring_without_jd"):
            return {
                **state,
                "response": (
                    "No scoring result found in this session. "
                    "Please score a resume first, then ask to correct the scores."
                ),
            }

        candidates = last.get("candidates", [])
        weights    = last.get("weights", {})

        if not candidates:
            return {**state, "response": "Could not find candidate data from the last session."}

        extracted = _extract_score_corrections(message, candidates[0].get("section_scores", {}), candidates)
        if not extracted:
            return {
                **state,
                "response": (
                    "I could not extract specific score values from your message. "
                    "Please be explicit, e.g.: _\"Ali's experience score should be 3.2\"_"
                ),
            }

        # Identify which candidate
        candidate_name = extracted.get("candidate_name")
        corrections    = extracted.get("corrections", {})

        if not corrections:
            return {
                **state,
                "response": "No score corrections could be extracted. Please specify section and value.",
            }

        # Find matching candidate
        target = None
        if candidate_name:
            # fuzzy name match — lowercase contains
            name_lower = candidate_name.lower()
            for c in candidates:
                if name_lower in c["name"].lower() or c["name"].lower() in name_lower:
                    target = c
                    break
        if not target:
            if len(candidates) == 1:
                target = candidates[0]
            else:
                names = ", ".join(c["name"] for c in candidates)
                return {
                    **state,
                    "response": (
                        f"Multiple candidates were scored: {names}. "
                        f"Please specify whose scores to correct, "
                        f"e.g.: _\"Ali's experience score should be 3.2\"_"
                    ),
                }

        current_scores  = target.get("section_scores", {})
        scoring_db_id   = target.get("scoring_result_id")

        # Validate
        invalid = [k for k in corrections if k not in SECTIONS]
        if invalid:
            return {**state, "response": f"Unknown section(s): {invalid}. Valid: {SECTIONS}"}

        for sec, val in corrections.items():
            if not isinstance(val, (int, float)) or val < 0:
                return {**state, "response": f"Invalid value for {sec}: {val}"}
            max_w = weights.get(sec, 5.0)
            if val > max_w + 0.05:
                return {
                    **state,
                    "response": (
                        f"Score for **{sec}** ({val}) exceeds its weight ({max_w}). "
                        f"Please enter a value ≤ {max_w}."
                    ),
                }

        merged_scores = {**current_scores, **corrections}
        corrected_overall = round(sum(merged_scores.values()), 2)

        # Store to DB + ChromaDB
        try:
            db.store_scoring_feedback(
                scoring_result_id=scoring_db_id,
                original_scores=current_scores,
                corrected_scores=merged_scores,
                corrected_by=user_id,
                hr_comments=message,
            )
            logger.info(f"correction_node: score feedback stored for {target['name']} db_id={scoring_db_id}")
        except Exception as e:
            logger.error(f"Score feedback store failed: {e}")
            return {**state, "response": f"Failed to save score correction: {e}"}

        # Update candidates list in last_hr_action
        updated_candidates = [
            {**c, "section_scores": merged_scores} if c["name"] == target["name"] else c
            for c in candidates
        ]
        updated_action = {**last, "candidates": updated_candidates}

        # Format response
        rows = "\n".join(
            f"| {s.replace('_', ' ').title()} | {current_scores.get(s, '?')} → **{merged_scores[s]}** |"
            if s in corrections else
            f"| {s.replace('_', ' ').title()} | {merged_scores.get(s, '?')} |"
            for s in SECTIONS
        )

        response = (
            f"**Score Correction Saved for {target['name']}** ✅\n\n"
            f"| Section | Score |\n"
            f"|---|---|\n"
            f"{rows}\n"
            f"| **Overall** | **{corrected_overall}/10** — {_fit_level(corrected_overall)} |\n\n"
            f"This correction has been saved as a learning example and will improve "
            f"future scoring for similar roles."
        )

        return {**state, "response": response, "last_hr_action": updated_action}

    # Should not reach here
    return {**state, "response": "Unknown correction intent."}
