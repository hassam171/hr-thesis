"""Auth guard node — checks role vs intent permissions."""
from __future__ import annotations
from src.graph.state import AgentState
from src.graph.permissions import is_allowed, INTENT_LABELS, Intent
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Friendly denial messages per module
_DENIAL: dict[str, str] = {
    "HR_":       "The recruitment pipeline is available to HR staff only.",
    "FINANCE_":  "Finance operations are available to Finance staff only.",
    "ADMIN_":    "Admin operations are available to the DBA only.",
    "LEAVE_VIEW_ALL":      "Viewing all employee leaves requires HR or DBA access.",
    "LEAVE_VIEW_EMPLOYEE": "Viewing another employee's leaves requires HR or DBA access.",
    "LEAVE_APPROVE":       "Approving leave requests requires HR or DBA access.",
    "LEAVE_REJECT":        "Rejecting leave requests requires HR or DBA access.",
}


def _denial_message(intent: str, role: str) -> str:
    for prefix, msg in _DENIAL.items():
        if intent.startswith(prefix) or intent == prefix.rstrip("_"):
            return msg
    label = INTENT_LABELS.get(Intent(intent), intent)
    return f"You do not have permission to perform: {label}."


def run(state: AgentState) -> AgentState:
    intent = state.get("intent", "UNKNOWN")
    role   = state.get("user_role", "Other")
    allowed = is_allowed(intent, role)

    if not allowed:
        logger.warning(f"auth_node BLOCKED: intent={intent} role={role}")

    return {
        **state,
        "allowed": allowed,
        "response": None if allowed else _denial_message(intent, role),
    }
