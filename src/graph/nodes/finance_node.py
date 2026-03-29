"""
Finance node — stub for finance agents (built in a future phase).

Author: Hassam Kafeel
"""
from __future__ import annotations

from src.graph.permissions import Intent
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)

_STUBS: dict[str, str] = {
    Intent.FINANCE_REPORT: (
        "The **Finance Report** module is not yet built.\n"
        "_Coming in the Finance development phase._"
    ),
    Intent.FINANCE_QUERY: (
        "**Financial Data Query** is not yet available.\n"
        "_Coming in the Finance development phase._"
    ),
    Intent.FINANCE_PAYROLL: (
        "**Payroll Operations** are not yet available.\n"
        "_Coming in the Finance development phase._"
    ),
}


def run(state: AgentState) -> AgentState:
    intent   = state.get("intent", "")
    response = _STUBS.get(intent, "Finance feature not yet available.")
    logger.debug(f"finance_node stub: intent={intent}")
    return {**state, "response": response}
