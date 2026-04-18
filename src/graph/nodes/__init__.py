# Graph nodes — one module per domain node in the LangGraph StateGraph.
#
# Each module exposes a single `run(state: AgentState) -> AgentState` function.
# The main_graph.py wires them together; nothing here knows about routing.
#
# Node responsibilities:
#   intent_node      — LLM classifies raw message into Intent + extracts slots
#   auth_node        — blocks intents the user's role is not permitted for
#   slot_check_node  — asks follow-up questions if required slots are missing
#   leave_node       — LEAVE_* intents → LeaveAgent (11 tools)
#   resume_node      — HR_EXTRACT_RESUME → ResumeExtractorAgent (7 tools)
#   scoring_node     — HR_SCORE_WITH_JD / HR_SCORE_WITHOUT_JD → ResumeScoringAgent (13 tools)
#                      auto-chains BiasAgent when batch >= 2 candidates
#   bias_node        — HR_BIAS_CHECK → BiasAgent (7 tools), standalone audit
#   explain_node     — HR_EXPLAIN_SCORE → ExplainAgent (5 tools), score explanation
#   hr_pipeline_node — HR_JD_WEIGHT_ASSIGN / HR_RANK_*
#   finance_node     — FINANCE_* intents → FinanceAgent (7 tools)
#   project_node     — PROJECT_* intents → ProjectManagementAgent (7 tools)
#   general_node     — GENERAL_QUERY / UNKNOWN / ADMIN_* (freeform Q&A)

from src.graph.nodes import (  # noqa: F401 — re-exported for main_graph convenience
    auth_node,
    bias_node,
    correction_node,
    explain_node,
    finance_node,
    general_node,
    hr_pipeline_node,
    intent_node,
    leave_node,
    parallel_extract_node,
    parallel_weight_node,
    project_node,
    resume_node,
    scoring_node,
    slot_check_node,
)
