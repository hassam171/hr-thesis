"""
Bias Detection Node — Standalone HR_BIAS_CHECK handler.

Wraps BiasAgent for standalone use: HR explicitly asks for a bias audit
on a previously-scored batch of candidates.

Two input modes:
  1. Session state — reads state["scored_resumes"] populated by a prior
     scoring_node batch run in the same session
  2. Uploaded results — HR uploads a JSON file of scoring results

The orchestrated path (auto-bias after batch scoring) is handled directly
inside scoring_node.py — this node covers the explicit standalone intent.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

from typing import Any

from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)

_bias_agent = None


def _get_bias_agent():
    global _bias_agent
    if _bias_agent is None:
        from src.agents.bias_agent import BiasAgent
        _bias_agent = BiasAgent()
    return _bias_agent


def run(state: AgentState) -> dict[str, Any]:
    """
    LangGraph node: run standalone bias detection audit.

    Reads from state:
      state["scored_resumes"]  — list of ScoringResult dicts from prior batch
      state["agent_output"]    — fallback if scored_resumes not in state
      state["slots"]           — jd_text, role_title context
      state["messages"]        — for last user message

    Writes to state:
      state["response"]        — formatted bias report for chat
      state["bias_report"]     — structured BiasReport dict
    """
    from langchain_core.messages import AIMessage

    messages     = state.get("messages", [])
    slots        = state.get("slots", {})
    scored_resumes = state.get("scored_resumes") or []
    agent_output   = state.get("agent_output") or {}

    # Try to pull from agent_output if scored_resumes not populated
    if not scored_resumes and isinstance(agent_output, dict):
        scored_resumes = agent_output.get("results") or []

    jd_text    = slots.get("jd_text", "")
    role_title = slots.get("role_title", "") or slots.get("jd_role", "")

    # ── guard: need at least 2 candidates ────────────────────────────────────
    if len(scored_resumes) < 2:
        response = (
            "**Bias Detection**\n\n"
            "I need scored results for at least 2 candidates to run a bias audit.\n\n"
            "Please first score a batch of resumes against a job description "
            "(upload multiple resumes with the JD), then ask me to check for bias."
        )
        return {
            "messages": messages + [AIMessage(content=response)],
            "response": response,
        }

    # ── run bias agent ────────────────────────────────────────────────────────
    try:
        agent  = _get_bias_agent()
        report = agent.run(
            scored_results=scored_resumes,
            jd_text=jd_text,
            jd_role=role_title,
        )
        response = _format_bias_response(report)
        return {
            "messages":   messages + [AIMessage(content=response)],
            "response":   response,
            "bias_report": report.to_dict(),
        }

    except Exception as exc:
        logger.error(f"BiasAgent error in bias_node: {exc}", exc_info=True)
        err = (
            f"**Bias detection failed.**\n\n"
            f"Error: {exc}\n\n"
            "_Please try again or check the system logs._"
        )
        return {
            "messages": messages + [AIMessage(content=err)],
            "response": err,
        }


def _format_bias_response(report) -> str:
    """Format a BiasReport for chat display."""
    from src.agents.bias_agent import BiasReport

    fairness_emoji = {
        "Fair":          "✅",
        "Minor Bias":    "🟡",
        "Moderate Bias": "🟠",
        "Severe Bias":   "🔴",
    }.get(report.fairness_label, "⚪")

    prestige_icon = "⚠️" if report.prestige_bias_detected else "✓"
    gender_icon   = "⚠️" if report.gender_bias_detected   else "✓"

    lines = [
        f"**Bias Audit Report — {report.n_candidates} candidates**",
        "",
        f"{fairness_emoji} **Fairness Score: {report.fairness_score:.0f}/100 — {report.fairness_label}**",
        "",
        f"| Signal | Gap | Status |",
        f"|---|---|---|",
        f"| {prestige_icon} University Prestige | {report.prestige_bias_gap:+.2f} pts | "
        f"{'Detected' if report.prestige_bias_detected else 'Not detected'} |",
        f"| {gender_icon} Gender (name-inferred) | {report.gender_bias_gap:+.2f} pts | "
        f"{'Detected' if report.gender_bias_detected else 'Not detected'} |",
    ]

    if report.flagged_candidates:
        lines += ["", f"**Flagged Candidates ({len(report.flagged_candidates)}):**"]
        for fc in report.flagged_candidates[:5]:
            lines.append(
                f"  ⚠ {fc.get('candidate')} (rank {fc.get('rank')}, {fc.get('tier')}) — "
                f"{fc.get('reason', '')[:100]}"
            )

    if report.findings:
        lines += ["", "**Findings:**"]
        for f in report.findings[:5]:
            lines.append(f"  • {f}")

    if report.recommendations:
        lines += ["", "**Recommendations:**"]
        for r in report.recommendations[:5]:
            lines.append(f"  → {r}")

    conf_emoji = "🟢" if report.confidence >= 0.8 else "🟡" if report.confidence >= 0.5 else "🔴"
    lines += [
        "",
        f"{conf_emoji} Confidence: {report.confidence:.0%}  "
        f"· Latency: {report.latency_ms/1000:.1f}s",
    ]

    return "\n".join(lines)
