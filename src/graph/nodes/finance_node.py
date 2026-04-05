"""
Finance Node — thin wrapper around FinanceAgent.

Builds a natural-language message from the classified intent + slots,
delegates to FinanceAgent.run(), and returns the response.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
"""
from __future__ import annotations

from src.agents.finance_agent import FinanceAgent, get_finance_agent
from src.graph.permissions import Intent
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── confidence badge ──────────────────────────────────────────────────────────
_CONF_EMOJI = {
    "very_high": "🟢",
    "high":      "🟢",
    "medium":    "🟡",
    "low":       "🟡",
    "very_low":  "🔴",
}


def _build_message(intent: str, slots: dict, user_id: int) -> str:
    """Convert structured intent + slots into natural language for the agent."""
    if intent == Intent.FINANCE_VIEW_SALARIES:
        dept = slots.get("department", "").strip()
        if dept:
            return f"Show me all employee salaries in the {dept} department."
        return "Show me a salary overview of all employees."

    if intent == Intent.FINANCE_RUN_PAYROLL:
        month = slots.get("month", "").strip()
        if month:
            return f"Run payroll for {month}."
        return "Run payroll for the current month."

    if intent == Intent.FINANCE_INCREMENT:
        name  = slots.get("employee_name_or_pin", "").strip()
        pct   = slots.get("increment_percent", "").strip()
        parts = []
        if name:
            parts.append(f"for {name}")
        if pct:
            parts.append(f"a {pct}% salary increment")
        return f"Give {' '.join(parts)}." if parts else "Apply a salary increment."

    if intent == Intent.FINANCE_BUDGET_QUERY:
        dept = slots.get("department", "").strip()
        if dept:
            return f"Show me the budget status for the {dept} department."
        return "Show me the budget status for all departments."

    # fallback — pass through whatever the user said
    return slots.get("raw_input", "Help me with a finance query.")


# ── main entry point ──────────────────────────────────────────────────────────

def run(state: AgentState) -> AgentState:
    intent  = state.get("intent", "")
    slots   = state.get("slots", {})
    user_id = state.get("user_id")
    role    = state.get("user_role", "")

    logger.debug(f"finance_node: intent={intent} user_id={user_id}")

    message = _build_message(intent, slots, user_id)

    try:
        agent  = get_finance_agent()
        result = agent.run(
            message   = message,
            user_id   = user_id,
            user_role = role,
        )

        # append confidence footer for DBA/Finance roles
        badge    = _CONF_EMOJI.get(result.confidence_level, "🟡")
        response = result.response

        if role in ("DBA", "Finance"):
            response += (
                f"\n\n---\n"
                f"*{badge} Confidence: {result.confidence_level} "
                f"({result.confidence:.2f}) · "
                f"Tools: {', '.join(result.tools_called) or 'none'} · "
                f"{result.latency_ms}ms*"
            )

    except Exception as exc:
        logger.error(f"finance_node error: {exc}", exc_info=True)
        response = (
            "I encountered an error processing your finance request. "
            "Please try again or contact your system administrator."
        )

    return {**state, "response": response}
