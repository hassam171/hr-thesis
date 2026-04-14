"""
Main LangGraph Orchestrator — HR Management System

Single StateGraph that all agents flow through. Adding a new agent
means: (1) add intents to permissions.py, (2) add a node here.
Nothing else changes — the intent classifier and auth check are shared.

Flow:
  START
    │
    ▼
  intent_node         ← LLM classifies message, extracts slots
    │
    ▼
  auth_node           ← checks role vs intent permissions table
    │
    ├─ BLOCKED ──────► END  (response = denial message)
    │
    ▼
  slot_check_node     ← verifies required slots are filled
    │
    ├─ MISSING ──────► END  (response = follow-up question)
    │
    ▼
  route_intent        ← pass-through node for conditional routing
    │
    ├──► leave_node         LEAVE_* intents
    ├──► resume_node        HR_EXTRACT_RESUME
    ├──► scoring_node       HR_SCORE_WITH_JD / HR_SCORE_WITHOUT_JD (auto-chains BiasAgent on batch)
    ├──► bias_node          HR_BIAS_CHECK (standalone audit)
    ├──► explain_node       HR_EXPLAIN_SCORE (score explanation + XAI)
    ├──► hr_pipeline_node   HR_JD_WEIGHT_ASSIGN / HR_RANK_*
    ├──► finance_node       FINANCE_* intents
    └──► general_node       GENERAL_QUERY / UNKNOWN / ADMIN_*
    │
    ▼
  END  →  state["response"] returned to Streamlit

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from src.graph.permissions import (
    MODULE_FINANCE, MODULE_HR, MODULE_LEAVE,
    Intent,
)
from src.graph.state import AgentState
from src.graph.nodes import (
    auth_node,
    bias_node,
    explain_node,
    finance_node,
    general_node,
    hr_pipeline_node,
    intent_node,
    leave_node,
    resume_node,
    scoring_node,
    slot_check_node,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── routing functions (conditional edges) ─────────────────────────────────────

def _after_auth(state: AgentState) -> str:
    """If blocked, go straight to END. Otherwise check slots."""
    if not state.get("allowed", True):
        return "end"
    return "slot_check"


def _after_slot_check(state: AgentState) -> str:
    """If slots missing, go to END (with follow-up). Otherwise route by intent."""
    if state.get("missing_slots"):
        return "end"
    return "route"


def _route_by_intent(state: AgentState) -> str:
    """
    Map classified intent to the correct domain node name.

    Resume extraction gets its own node (resume_node) so it can be
    invoked independently of the rest of the HR pipeline (weight
    assignment, scoring, ranking) which live in hr_pipeline_node.
    """
    intent_str = state.get("intent", "UNKNOWN")

    try:
        intent = Intent(intent_str)
    except ValueError:
        return "general"

    if intent in MODULE_LEAVE:
        return "leave"

    # Resume extraction has its own dedicated node
    if intent == Intent.HR_EXTRACT_RESUME:
        return "resume"

    # Scoring intents go to dedicated scoring node
    if intent in (Intent.HR_SCORE_WITH_JD, Intent.HR_SCORE_WITHOUT_JD):
        return "scoring"

    # Standalone bias audit
    if intent == Intent.HR_BIAS_CHECK:
        return "bias"

    # Score explanation
    if intent == Intent.HR_EXPLAIN_SCORE:
        return "explain"

    # Remaining HR pipeline intents (weight assign, rank)
    if intent in MODULE_HR:
        return "hr_pipeline"

    if intent in MODULE_FINANCE:
        return "finance"

    # GENERAL_QUERY, UNKNOWN, ADMIN intents (admin is UI-driven, chat explains)
    return "general"


# ── graph builder ──────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # ── nodes ──────────────────────────────────────────────────────────────────
    graph.add_node("intent",       intent_node.run)
    graph.add_node("auth",         auth_node.run)
    graph.add_node("slot_check",   slot_check_node.run)
    graph.add_node("leave",        leave_node.run)
    graph.add_node("resume",       resume_node.run)        # HR_EXTRACT_RESUME
    graph.add_node("scoring",      scoring_node.scoring_node)  # HR_SCORE_WITH_JD / WITHOUT_JD (+ auto-bias)
    graph.add_node("bias",         bias_node.run)           # HR_BIAS_CHECK standalone
    graph.add_node("explain",      explain_node.run)         # HR_EXPLAIN_SCORE
    graph.add_node("hr_pipeline",  hr_pipeline_node.run)    # weight assign, rank
    graph.add_node("finance",      finance_node.run)
    graph.add_node("general",      general_node.run)

    # ── edges ───────────────────────────────────────────────────────────────────
    graph.add_edge(START, "intent")
    graph.add_edge("intent", "auth")

    graph.add_conditional_edges(
        "auth",
        _after_auth,
        {"end": END, "slot_check": "slot_check"},
    )

    graph.add_conditional_edges(
        "slot_check",
        _after_slot_check,
        {"end": END, "route": "route_intent"},
    )

    # dummy pass-through node for routing (conditional edges need a node target)
    graph.add_node("route_intent", lambda s: s)
    graph.add_conditional_edges(
        "route_intent",
        _route_by_intent,
        {
            "leave":       "leave",
            "resume":      "resume",
            "scoring":     "scoring",
            "bias":        "bias",
            "explain":     "explain",
            "hr_pipeline": "hr_pipeline",
            "finance":     "finance",
            "general":     "general",
        },
    )

    graph.add_edge("leave",       END)
    graph.add_edge("resume",      END)
    graph.add_edge("scoring",     END)
    graph.add_edge("bias",        END)
    graph.add_edge("explain",     END)
    graph.add_edge("hr_pipeline", END)
    graph.add_edge("finance",     END)
    graph.add_edge("general",     END)

    return graph


# ── compiled singleton (cached — compiled once per process) ───────────────────

@lru_cache(maxsize=1)
def get_compiled_graph():
    logger.info("Compiling LangGraph orchestrator...")
    compiled = build_graph().compile()
    logger.info("LangGraph orchestrator ready")
    return compiled


# ── public API ────────────────────────────────────────────────────────────────

def run_graph(
    message: str,
    user_id: int,
    user_name: str,
    user_role: str,
    slots: dict | None = None,
    history: list[dict] | None = None,
    uploaded_files: list[dict] | None = None,
    pending_intent: str | None = None,
) -> str:
    """
    Process one user message through the full agent graph.

    Args:
        message:   Raw user text.
        user_id:   DB user id.
        user_name: Full name (for greetings).
        user_role: Role string (DBA / HR / Finance / IT / Other).
        slots:     Accumulated slots from previous turn (for multi-turn filling).
        history:   Chat history list for context in general_node.

    Returns:
        Response string to display in the chat UI.
    """
    graph = get_compiled_graph()

    initial_state: AgentState = {
        "user_id":           user_id,
        "user_name":         user_name,
        "user_role":         user_role,
        "messages":          history or [],
        "raw_input":         message,
        "intent":            None,
        "intent_confidence": 0.0,
        "intent_label":      None,
        "allowed":           True,
        "slots":             {**(slots or {}), "_pending_intent": pending_intent or ""},
        "missing_slots":     [],
        "follow_up":         None,
        "response":          None,
        "error":             None,
        "next_node":         None,
        "uploaded_files":    uploaded_files or [],
    }

    try:
        final_state = graph.invoke(initial_state)
        response    = final_state.get("response") or "I could not process that request."

        logger.info(
            f"Graph completed: intent={final_state.get('intent')} "
            f"allowed={final_state.get('allowed')} "
            f"missing={final_state.get('missing_slots')}"
        )
        return response, final_state

    except Exception as exc:
        logger.error(f"Graph execution error: {exc}", exc_info=True)
        return "Something went wrong. Please try again.", initial_state
