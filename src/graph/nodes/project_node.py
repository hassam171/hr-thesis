"""
Project Management Node — LangGraph handler for PROJECT_* intents.

Routes all project management queries to ProjectManagementAgent.
Reads user message directly — no required slots (agent handles free-form queries).

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

from src.agents.project_agent import ProjectManagementAgent
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)

_agent: ProjectManagementAgent | None = None


def _get_agent() -> ProjectManagementAgent:
    global _agent
    if _agent is None:
        _agent = ProjectManagementAgent()
    return _agent


def run(state: AgentState) -> dict:
    """
    Handle PROJECT_* intents — delegate to ProjectManagementAgent.
    """
    message   = state.get("raw_input", "")
    user_role = state.get("user_role", "DBA")
    user_name = state.get("user_name", "")
    intent    = state.get("intent", "PROJECT_QUERY")

    logger.info(f"project_node: intent={intent} user={user_name}")

    if not message:
        return {
            "messages":  state.get("messages", []) + [{"role": "assistant", "content": "Please ask a project management question."}],
            "response":  "Please ask a project management question.",
        }

    try:
        agent  = _get_agent()
        result = agent.run(message=message, user_role=user_role)

        response = result.response or "I could not retrieve project information. Please try again."

        # Append confidence footer for DBA
        if user_role == "DBA" and result.confidence < 0.6:
            response += f"\n\n_Confidence: {result.confidence:.0%} — limited data retrieved._"

        logger.info(
            f"project_node complete: tools={result.tools_called} "
            f"conf={result.confidence:.0%} latency={result.latency_ms:.0f}ms"
        )

    except Exception as exc:
        logger.error(f"project_node error: {exc}", exc_info=True)
        response = "I encountered an error retrieving project information. Please try again."

    updated_messages = state.get("messages", []) + [
        {"role": "user",      "content": message},
        {"role": "assistant", "content": response},
    ]

    return {
        "messages": updated_messages,
        "response": response,
    }
