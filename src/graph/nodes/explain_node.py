"""
Score Explanation Node — HR_EXPLAIN_SCORE handler.

HR asks: "Why did Ahmed score 6.2?" or "Explain candidate 42".
This node resolves the target candidate from state, then runs
ExplainAgent to produce one coherent natural-language explanation.

Input resolution priority:
  1. state["slots"]["candidate_name_or_id"]  — from intent slot extraction
  2. state["scored_resumes"]                 — list of prior batch results
  3. state["agent_output"]["results"]        — fallback

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import re
from typing import Any

from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)

_explain_agent = None


def _get_explain_agent():
    global _explain_agent
    if _explain_agent is None:
        from src.agents.explain_agent import ExplainAgent
        _explain_agent = ExplainAgent()
    return _explain_agent


def run(state: AgentState) -> dict[str, Any]:
    """
    LangGraph node: explain a candidate's resume score.

    Reads from state:
      state["slots"]["candidate_name_or_id"]  — who to explain
      state["scored_resumes"]                 — prior batch results
      state["bias_report"]                    — prior bias report (optional)
      state["messages"]                       — for last user message

    Writes to state:
      state["response"]     — formatted explanation for chat
      state["explanation"]  — raw explanation string
    """
    from langchain_core.messages import AIMessage

    messages       = state.get("messages", [])
    slots          = state.get("slots", {})
    scored_resumes = state.get("scored_resumes") or []
    bias_report    = state.get("bias_report")
    agent_output   = state.get("agent_output") or {}

    # Fallback: pull results from agent_output if scored_resumes not set
    if not scored_resumes and isinstance(agent_output, dict):
        scored_resumes = agent_output.get("results") or []

    # ── resolve which candidate to explain ───────────────────────────────────
    candidate_id = slots.get("candidate_name_or_id", "").strip()
    scoring_result = None

    # Auto-explain path after scoring: if no explicit target is provided but
    # scoring results exist in state, explain the latest/single result.
    if not candidate_id and scored_resumes:
        scoring_result = scored_resumes[0]
        candidate_id = str(scoring_result.get("candidate_name", "")).strip()

    if not candidate_id:
        # Try to pull from the last chat message (user or assistant)
        last_msg = _message_content(messages[-1]) if messages else ""
        candidate_id = last_msg.strip()  # let ExplainAgent parse it

    if not candidate_id:
        response = (
            "**Score Explanation**\n\n"
            "Please tell me which candidate you'd like me to explain. "
            "You can say the candidate's name or their scoring result ID.\n\n"
            "_Example: 'explain Ahmed Raza's score' or 'explain candidate 42'_"
        )
        return {
            "messages": messages + [AIMessage(content=response)],
            "response": response,
        }

    # ── find the matching scoring result in session ──────────────────────────
    if scored_resumes:
        name_lower = str(candidate_id).lower()
        if not scoring_result:
            scoring_result = next(
                (r for r in scored_resumes
                 if name_lower in str(r.get("candidate_name", "")).lower()
                 or str(r.get("id", "")) == str(candidate_id)),
                None,
            )
        if not scoring_result:
            # Try numeric ID
            try:
                target_id = int(candidate_id)
                scoring_result = next(
                    (r for r in scored_resumes if r.get("db_id") == target_id),
                    None,
                )
            except (ValueError, TypeError):
                pass

    # ── guard: no results in session at all ──────────────────────────────────
    if not scored_resumes and not scoring_result:
        response = (
            "**Score Explanation**\n\n"
            "I don't have any scoring results in this session yet. "
            "Please score one or more resumes first, then ask me to explain a score."
        )
        return {
            "messages": messages + [AIMessage(content=response)],
            "response": response,
        }

    # ── run explain agent ─────────────────────────────────────────────────────
    try:
        agent  = _get_explain_agent()
        result = agent.run(
            candidate_identifier = candidate_id,
            scoring_result       = scoring_result,
            bias_report          = bias_report,
            batch_results        = scored_resumes,
        )
        explain_block = _format_explanation(result)
        previous_response = _scoring_markdown_for_merge(state, messages)
        # If scoring just ran in this same graph execution, keep the full scoring
        # breakdown and append explainability instead of replacing it.
        if previous_response:
            response = f"{previous_response}\n\n---\n\n{explain_block}"
        else:
            response = explain_block
        return {
            "messages":    messages + [AIMessage(content=response)],
            "response":    response,
            "explanation": result.explanation,
        }

    except Exception as exc:
        logger.error(f"ExplainAgent error: {exc}", exc_info=True)
        err = (
            f"**Score explanation failed.**\n\n"
            f"Error: {exc}\n\n"
            "_Please try again or check the system logs._"
        )
        return {
            "messages": messages + [AIMessage(content=err)],
            "response": err,
        }


def _format_explanation(result) -> str:
    """Format an ExplainResult for chat display."""
    from src.agents.explain_agent import ExplainResult

    bias_note = ""
    if result.bias_flag_noted:
        bias_note = "\n\n> ⚠️ **Bias flag noted** — this candidate was flagged by the Bias Detection Agent. HR review recommended before finalising."

    conf_emoji = "🟢" if result.confidence >= 0.8 else "🟡" if result.confidence >= 0.5 else "🔴"

    cleaned_explanation = _clean_explanation_text(result.explanation)

    return (
        f"**Score Explanation — {result.candidate_name}**\n"
        f"Role: {result.jd_role}  |  Score: {result.overall_score:.1f}/10  |  "
        f"Fit: {result.fit_level}  |  Peer rank: {result.peer_rank}\n\n"
        f"{cleaned_explanation}"
        f"{bias_note}\n\n"
        f"{conf_emoji} Confidence: {result.confidence:.0%}  "
        f"· Latency: {result.latency_ms/1000:.1f}s"
    )


def _message_content(msg: Any) -> str:
    if msg is None:
        return ""
    if hasattr(msg, "content"):
        return str(getattr(msg, "content", "") or "")
    if isinstance(msg, dict):
        return str(msg.get("content", "") or "")
    return ""


def _scoring_markdown_for_merge(state: dict[str, Any], messages: list[Any]) -> str:
    """
    Prefer state['response'] set by scoring_node; else last message that looks
    like the scoring table (for backwards compatibility).
    """
    r = (state.get("response") or "").strip()
    if r and any(
        marker in r for marker in ("Resume Scoring", "Batch Scoring", "Section Breakdown")
    ):
        return r
    for msg in reversed(messages or []):
        c = _message_content(msg).strip()
        if c and any(
            marker in c for marker in ("Resume Scoring", "Batch Scoring", "Section Breakdown")
        ):
            return c
    return r


def _clean_explanation_text(text: str) -> str:
    """Remove tool-call leakage and boilerplate from explanation text."""
    s = (text or "").strip()
    # Remove agent/tool chatter that sometimes leaks into final prose.
    s = re.sub(r"I will now call\s+validate_explanation\([^)]*\)\s*\.?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^The final answer is:\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\n{2,}", "\n\n", s).strip()
    # Remove trivial numeric-only leftovers like duplicated "4.15".
    if re.fullmatch(r"[\d\.\s]+", s or ""):
        return "The candidate's score reflects section-level alignment with JD priorities, with clear strengths and gaps identified by the scoring agent."
    return s
