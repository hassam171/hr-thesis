"""
HR Pipeline node — stub for recruitment agents (built in next phase).

When the scoring/ranking/bias agents are ready, replace the stub
responses below with actual agent calls. The graph wiring never changes.

Intents handled:
  HR_SCORE_WITH_JD / HR_SCORE_WITHOUT_JD / HR_JD_WEIGHT_ASSIGN
  HR_RANK_RESUMES / HR_EXPLAIN_SCORE / HR_BIAS_CHECK

Author: Hassam Kafeel
"""
from __future__ import annotations

from src.graph.permissions import Intent
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── stub responses — replace with real agent calls when built ─────────────────
_STUBS: dict[str, str] = {
    Intent.HR_JD_WEIGHT_ASSIGN: (
        "The **JD Weight Assignment** agent is ready.\n\n"
        "Please paste the job description text below, or upload a JD PDF "
        "using the file uploader (coming in the UI phase).\n\n"
        "_This agent is already built and tested — UI integration in progress._"
    ),
    Intent.HR_SCORE_WITH_JD: (
        "The **Resume Scoring Pipeline** is not yet connected to chat.\n\n"
        "It will be available here once the extractor and scoring agents are built.\n"
        "_Coming in the next development phase._"
    ),
    Intent.HR_SCORE_WITHOUT_JD: (
        "**General Resume Assessment** is not yet connected to chat.\n"
        "_Coming in the next development phase._"
    ),
    Intent.HR_RANK_RESUMES: (
        "**Candidate Ranking** will be available after scoring is complete.\n"
        "_Coming in the next development phase._"
    ),
    Intent.HR_EXPLAIN_SCORE: (
        "**Score Explanation** agent is not yet connected.\n"
        "_Coming in the next development phase._"
    ),
    Intent.HR_BIAS_CHECK: (
        "**Bias Detection** agent is not yet connected.\n"
        "_Coming in the next development phase._"
    ),
}


def run(state: AgentState) -> AgentState:
    intent   = state.get("intent", "")
    response = _STUBS.get(intent, "HR pipeline feature not yet available.")
    logger.debug(f"hr_pipeline_node stub: intent={intent}")
    return {**state, "response": response}


# ── plug-in point ─────────────────────────────────────────────────────────────
# When scoring agent is ready, replace the relevant stub above with:
#
#   from src.agents.scoring_agent import ScoringAgent
#   _scorer = ScoringAgent()
#
#   if intent == Intent.HR_SCORE_WITH_JD:
#       result = _scorer.run(slots["jd_text"], slots["resume_files"])
#       response = _format_scoring_result(result)
#
# Everything else — graph, permissions, intent agent — stays the same.
