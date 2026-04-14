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

    if not candidate_id:
        # Try to pull from the last user message
        last_msg = messages[-1].content if messages else ""
        candidate_id = last_msg  # let ExplainAgent parse it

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
    scoring_result = None
    if scored_resumes:
        name_lower = str(candidate_id).lower()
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
        response = _format_explanation(result)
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

    return (
        f"**Score Explanation — {result.candidate_name}**\n"
        f"Role: {result.jd_role}  |  Score: {result.overall_score:.1f}/10  |  "
        f"Fit: {result.fit_level}  |  Peer rank: {result.peer_rank}\n\n"
        f"{result.explanation}"
        f"{bias_note}\n\n"
        f"{conf_emoji} Confidence: {result.confidence:.0%}  "
        f"· Latency: {result.latency_ms/1000:.1f}s"
    )
