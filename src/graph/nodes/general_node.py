"""
General node — free LLM answer for GENERAL_QUERY and UNKNOWN.
No pipelines run. No DB writes.

Includes "switching agent" acknowledgement when the user changes topic
mid-flow (e.g., was filling leave slots, then asks "what's the weather?").
"""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from src.graph.permissions import INTENT_LABELS, Intent
from src.graph.state import AgentState
from src.llm.groq_client import get_llm
from src.db.database import db
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SYSTEM = (
    "You are the AI assistant for Bahria University AI Center HR Management System. "
    "Answer the user's question helpfully and concisely. "
    "If they ask what you can do, explain the available modules based on their role. "
    "Never invent HR decisions, scores, or data. Keep responses under 150 words."
)

_CAPABILITIES: dict[str, str] = {
    "DBA":     "add and manage employees, view all leave requests, run payroll, and chat with me.",
    "HR":      "approve/reject leave requests, run the resume scoring pipeline, "
               "and submit your own leave requests.",
    "Finance": "submit leave requests, view your leave history, run payroll, "
               "view salaries, give increments, and check department budgets.",
    "IT":      "submit leave requests and view your leave history.",
    "Other":   "submit leave requests and view your leave history.",
}

# Human-readable labels for each domain module (used in switching message)
_MODULE_LABELS: dict[str, str] = {
    "LEAVE":   "leave management",
    "HR":      "HR pipeline",
    "FINANCE": "finance",
}

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_llm(temperature=0.4)
    return _llm


def _switching_prefix(pending_intent: str) -> str:
    """
    Return a brief acknowledgement when the user switches away from an
    in-progress domain conversation (e.g., mid leave submission → general).
    """
    if not pending_intent:
        return ""

    # Map intent prefix to human label
    for prefix, label in _MODULE_LABELS.items():
        if pending_intent.startswith(prefix):
            return f"*(Switching from {label} — your previous request has been paused.)*\n\n"

    return "*(Switching topics.)*\n\n"


def run(state: AgentState) -> AgentState:
    intent  = state.get("intent", "GENERAL_QUERY")
    message = state["raw_input"]
    name    = state["user_name"].split()[0]
    role    = state["user_role"]

    # pending_intent injected into slots by run_graph as "_pending_intent"
    pending_intent = state.get("slots", {}).get("_pending_intent", "") or ""

    # if it was blocked by auth guard, response is already set
    if state.get("response"):
        return state

    # help / greeting shortcut — no LLM call needed
    msg_lower = message.lower().strip()
    if msg_lower in ("hi", "hello", "hey", "salam", "assalam"):
        prefix = _switching_prefix(pending_intent)
        caps   = _CAPABILITIES.get(role, "submit leave requests.")
        return {
            **state,
            "response": f"{prefix}Hello {name}! I can help you {caps}",
        }

    if any(w in msg_lower for w in ("help", "what can you do", "what can i do")):
        prefix = _switching_prefix(pending_intent)
        caps   = _CAPABILITIES.get(role, "submit leave requests.")
        return {
            **state,
            "response": (
                f"{prefix}Here is what you can do as **{role}**:\n\n"
                f"You can {caps}\n\n"
                f"Just type naturally — for example:\n"
                f'_"I need sick leave from 10 to 12 April"_'
            ),
        }

    # Deterministic operational question (avoid fuzzy LLM answer).
    if "how many employees" in msg_lower or "number of employees" in msg_lower or "total employees" in msg_lower:
        users = db.get_all_users()
        active = sum(1 for u in users if int(u.get("is_active", 0)) == 1)
        return {
            **state,
            "response": f"There are **{len(users)}** total employees in the system, with **{active}** currently active.",
        }

    # LLM for everything else
    prefix = _switching_prefix(pending_intent)
    try:
        history = state.get("messages", [])[-6:]   # last 3 turns for context
        context = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in history
        )
        user_prompt = (
            f"User role: {role}\n"
            f"Recent conversation:\n{context}\n\n"
            f"User says: {message}"
        )
        resp = _get_llm().invoke([
            SystemMessage(content=_SYSTEM),
            HumanMessage(content=user_prompt),
        ])
        response = prefix + resp.content.strip()
    except Exception as exc:
        logger.error(f"general_node LLM error: {exc}")
        response = (
            prefix +
            "I'm having trouble connecting to the AI right now. "
            "Please try again in a moment."
        )

    return {**state, "response": response}
