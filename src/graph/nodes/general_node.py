"""
General node — free LLM answer for GENERAL_QUERY and UNKNOWN.
No pipelines run. No DB writes.
"""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.graph.state import AgentState
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SYSTEM = (
    "You are the AI assistant for Bahria University AI Center HR Management System. "
    "Answer the user's question helpfully and concisely. "
    "If they ask what you can do, explain the available modules based on their role. "
    "Never invent HR decisions, scores, or data. Keep responses under 150 words."
)

_CAPABILITIES: dict[str, str] = {
    "DBA":     "add and manage employees, view all leave requests, and chat with me.",
    "HR":      "approve/reject leave requests, run the resume scoring pipeline, "
               "and submit your own leave requests.",
    "Finance": "submit leave requests, view your leave history, and soon: "
               "access financial reports and payroll.",
    "IT":      "submit leave requests and view your leave history.",
    "Other":   "submit leave requests and view your leave history.",
}

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = ChatOllama(
            model=Config.OLLAMA_MODEL,
            base_url=Config.OLLAMA_BASE_URL,
            temperature=0.4,
        )
    return _llm


def run(state: AgentState) -> AgentState:
    intent   = state.get("intent", "GENERAL_QUERY")
    message  = state["raw_input"]
    name     = state["user_name"].split()[0]
    role     = state["user_role"]

    # if it was blocked by auth guard, response is already set
    if state.get("response"):
        return state

    # help / greeting shortcut — no LLM call needed
    msg_lower = message.lower().strip()
    if msg_lower in ("hi", "hello", "hey", "salam", "assalam"):
        caps = _CAPABILITIES.get(role, "submit leave requests.")
        return {
            **state,
            "response": f"Hello {name}! I can help you {caps}",
        }

    if any(w in msg_lower for w in ("help", "what can you do", "what can i do")):
        caps = _CAPABILITIES.get(role, "submit leave requests.")
        return {
            **state,
            "response": (
                f"Here is what you can do as **{role}**:\n\n"
                f"You can {caps}\n\n"
                f"Just type naturally — for example:\n"
                f'_"I need sick leave from 10 to 12 April"_'
            ),
        }

    # LLM for everything else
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
        response = resp.content.strip()
    except Exception as exc:
        logger.error(f"general_node LLM error: {exc}")
        response = (
            "I'm having trouble connecting to the AI right now. "
            "Please try again in a moment."
        )

    return {**state, "response": response}
