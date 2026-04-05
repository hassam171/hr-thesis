"""
Leave node — thin dispatcher that routes to LeaveAgent.

All intelligence (tool calling, policy validation, negotiation, confidence
scoring) lives in src/agents/leave_agent.py. This node only:
  1. Assembles a natural-language message from the classified intent + slots
  2. Calls LeaveAgent.run()
  3. Returns the response to the graph state

Supported intents:
  LEAVE_SUBMIT / LEAVE_CANCEL
  LEAVE_VIEW_OWN / LEAVE_VIEW_ALL / LEAVE_VIEW_EMPLOYEE
  LEAVE_APPROVE / LEAVE_REJECT

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
"""
from __future__ import annotations

from src.agents.leave_agent import LeaveAgent
from src.graph.permissions import Intent
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Singleton — instantiated once per process
_agent: LeaveAgent | None = None

# Allow tests to inject a custom DB by replacing this module-level reference
db = None   # kept for backward-compat; LeaveAgent uses its own db ref


def _get_agent() -> LeaveAgent:
    global _agent
    if _agent is None:
        _agent = LeaveAgent()
    return _agent


def _build_message(intent: str, slots: dict, user_id: int) -> str:
    """
    Convert a classified intent + extracted slots into a natural-language
    message that LeaveAgent can understand and act on.
    """
    s = slots or {}

    if intent == Intent.LEAVE_SUBMIT:
        parts = [f"Please submit a {s.get('leave_type', 'leave')} leave request"]
        if s.get("from_date") and s.get("to_date"):
            parts.append(f"from {s['from_date']} to {s['to_date']}")
        elif s.get("from_date"):
            parts.append(f"starting {s['from_date']}")
        if s.get("reason"):
            parts.append(f"Reason: {s['reason']}")
        return ". ".join(parts) + f". My user ID is {user_id}."

    if intent == Intent.LEAVE_CANCEL:
        leave_id = s.get("leave_id", "")
        return (
            f"Please cancel my leave request #{leave_id}. My user ID is {user_id}."
        )

    if intent == Intent.LEAVE_VIEW_OWN:
        status = s.get("status_filter", "")
        if status:
            return f"Show my {status.lower()} leave requests. My user ID is {user_id}."
        return f"Show my leave history and current balance. My user ID is {user_id}."

    if intent == Intent.LEAVE_VIEW_ALL:
        status = s.get("status_filter", "")
        dept   = s.get("department_filter", "")
        parts  = ["Show all employee leave requests"]
        if status:
            parts.append(f"with status {status}")
        if dept:
            parts.append(f"for department {dept}")
        return ". ".join(parts) + "."

    if intent == Intent.LEAVE_VIEW_EMPLOYEE:
        query = s.get("employee_name_or_pin", "")
        status = s.get("status_filter", "")
        msg = f"Show leave history for employee '{query}'"
        if status:
            msg += f" filtered by status {status}"
        return msg + "."

    if intent == Intent.LEAVE_APPROVE:
        leave_id = s.get("leave_id", "")
        comments = s.get("comments", "")
        msg = f"Approve leave request #{leave_id}. Reviewer ID: {user_id}."
        if comments:
            msg += f" Comments: {comments}"
        return msg

    if intent == Intent.LEAVE_REJECT:
        leave_id = s.get("leave_id", "")
        comments = s.get("comments", "No reason provided.")
        return (
            f"Reject leave request #{leave_id}. Reviewer ID: {user_id}. "
            f"Reason: {comments}"
        )

    return f"Handle this leave request. User ID: {user_id}. Intent: {intent}. Details: {s}"


def run(state: AgentState) -> AgentState:
    intent   = state.get("intent", "")
    slots    = state.get("slots", {})
    uid      = state["user_id"]
    role     = state.get("user_role", "Other")

    message  = _build_message(intent, slots, uid)

    try:
        agent  = _get_agent()
        result = agent.run(
            message   = message,
            user_id   = uid,
            user_role = role,
        )
        response = result.response
        logger.info(
            f"leave_node: intent={intent} action={result.action_taken} "
            f"confidence={result.confidence:.3f}({result.confidence_level}) "
            f"tools={result.tools_called}"
        )
    except Exception as exc:
        logger.error(f"leave_node error: {exc}", exc_info=True)
        response = f"An error occurred processing your leave request: {exc}"

    return {**state, "response": response}
