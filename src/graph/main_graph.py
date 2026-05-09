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
    ├──► correction_node    HR_CORRECT_WEIGHTS / HR_CORRECT_SCORES
    ├──► hr_pipeline_node   HR_JD_WEIGHT_ASSIGN / HR_RANK_*
    ├──► finance_node       FINANCE_* intents
    ├──► project_node       PROJECT_* intents
    └──► general_node       GENERAL_QUERY / UNKNOWN / ADMIN_*
    │
    ▼
  END  →  state["response"] returned to Streamlit

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

from langgraph.graph import END, START, StateGraph

from src.graph.permissions import (
    MODULE_FINANCE, MODULE_HR, MODULE_LEAVE, MODULE_PROJECT,
    Intent,
)
from src.graph.state import AgentState
from src.graph.nodes import (
    auth_node,
    bias_node,
    correction_node,
    explain_node,
    finance_node,
    general_node,
    hr_pipeline_node,
    intent_node,
    leave_node,
    project_node,
    resume_node,
    scoring_node,
    slot_check_node,
    parallel_weight_node,
    parallel_extract_node,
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

    # Scoring intents go to parallel fan-out (weight + extract run simultaneously)
    if intent in (Intent.HR_SCORE_WITH_JD, Intent.HR_SCORE_WITHOUT_JD):
        return "scoring_fanout"

    # Standalone bias audit
    if intent == Intent.HR_BIAS_CHECK:
        return "bias"

    # Score explanation
    if intent == Intent.HR_EXPLAIN_SCORE:
        return "explain"

    # Correction intents
    if intent in (Intent.HR_CORRECT_WEIGHTS, Intent.HR_CORRECT_SCORES):
        return "correction"

    # Remaining HR pipeline intents (weight assign, rank)
    if intent in MODULE_HR:
        return "hr_pipeline"

    if intent in MODULE_FINANCE:
        return "finance"

    # Project management intents
    if intent in MODULE_PROJECT:
        return "project"

    # GENERAL_QUERY, UNKNOWN, ADMIN intents (admin is UI-driven, chat explains)
    return "general"


# ── graph builder ──────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # ── nodes ──────────────────────────────────────────────────────────────────
    graph.add_node("intent",           intent_node.run)
    graph.add_node("auth",             auth_node.run)
    graph.add_node("slot_check",       slot_check_node.run)
    graph.add_node("leave",            leave_node.run)
    graph.add_node("resume",           resume_node.run)
    graph.add_node("bias",             bias_node.run)
    graph.add_node("explain",          explain_node.run)
    graph.add_node("correction",       correction_node.run)
    graph.add_node("hr_pipeline",      hr_pipeline_node.run)
    graph.add_node("finance",          finance_node.run)
    graph.add_node("project",          project_node.run)
    graph.add_node("general",          general_node.run)

    # ── parallel scoring fan-out ───────────────────────────────────────────────
    # scoring_fanout is a pass-through that triggers two parallel branches:
    #   1. parallel_weight_node  → WeightAssignAgent (LLM, 3-8s)
    #   2. parallel_extract_node → PDF text extraction (CPU, 1-3s)
    # LangGraph runs both simultaneously, merges state, then runs scoring_node.
    graph.add_node("scoring_fanout",      lambda s: s)           # pass-through
    graph.add_node("parallel_weight",     parallel_weight_node.run)
    graph.add_node("parallel_extract",    parallel_extract_node.run)
    graph.add_node("scoring",             scoring_node.scoring_node)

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
            "leave":          "leave",
            "resume":         "resume",
            "scoring_fanout": "scoring_fanout",
            "bias":           "bias",
            "explain":        "explain",
            "correction":     "correction",
            "hr_pipeline":    "hr_pipeline",
            "finance":        "finance",
            "project":        "project",
            "general":        "general",
        },
    )

    graph.add_edge("leave",       END)
    graph.add_edge("resume",      END)
    graph.add_edge("bias",        END)
    graph.add_edge("explain",     END)
    graph.add_edge("correction",  END)
    graph.add_edge("hr_pipeline", END)
    graph.add_edge("finance",     END)
    graph.add_edge("project",     END)
    graph.add_edge("general",     END)

    # ── parallel fan-out wiring ────────────────────────────────────────────────
    # scoring_fanout → two nodes run simultaneously
    graph.add_edge("scoring_fanout", "parallel_weight")
    graph.add_edge("scoring_fanout", "parallel_extract")
    # both feed into scoring — LangGraph waits for both before running scoring
    graph.add_edge("parallel_weight",  "scoring")
    graph.add_edge("parallel_extract", "scoring")
    # Auto-run explainability after scoring so users always get rationale.
    graph.add_edge("scoring", "explain")
    graph.add_edge("explain", END)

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
    last_hr_action: dict | None = None,
    jd_weights: dict | None = None,
    extracted_resumes: list[dict] | None = None,
    scored_resumes: list[dict] | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> str:
    """
    Process one user message through the full agent graph.

    Args:
        message:        Raw user text.
        user_id:        DB user id.
        user_name:      Full name (for greetings).
        user_role:      Role string (DBA / HR / Finance / IT / Other).
        slots:          Accumulated slots from previous turn (for multi-turn filling).
        history:        Chat history list for context in general_node.
        last_hr_action: Structured output from last scoring/weight run (for correction intents).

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
        "last_hr_action":    last_hr_action,
        "jd_weights":        jd_weights,
        "extracted_resumes": extracted_resumes or [],
        "scored_resumes":    scored_resumes or [],
    }

    def _emit(node_name: str, node_update: dict | None = None) -> None:
        if not progress_callback:
            return
        node_update = node_update or {}
        labels = {
            "intent": "Intent detected. Routing request...",
            "auth": "Authenticating user permissions...",
            "slot_check": "Checking required inputs (JD/resume/role)...",
            "scoring_fanout": "Starting parallel pipeline (weights + extraction)...",
            "parallel_weight": "WeightAssignAgent: generating JD section weights...",
            "parallel_extract": "ResumeExtractorAgent: extracting structured resume data...",
            "scoring": "ResumeScoringAgent: scoring candidate(s)...",
            "explain": "ExplainAgent: generating explainability insights...",
            "bias": "BiasAgent: running fairness checks...",
            "leave": "LeaveAgent: processing leave workflow...",
            "project": "ProjectAgent: processing project workflow...",
            "finance": "FinanceAgent: processing finance workflow...",
            "general": "GeneralAgent: preparing response...",
            "hr_pipeline": "HR pipeline agent running...",
            "correction": "Applying HR correction request...",
        }
        if node_name == "intent":
            intent_name = node_update.get("intent")
            if intent_name:
                progress_callback(f"Intent detected: {intent_name}")
                return
        if node_name == "auth":
            allowed = node_update.get("allowed")
            if allowed is True:
                progress_callback("Authentication complete: user is allowed.")
                return
            if allowed is False:
                progress_callback("Authentication complete: access denied for this action.")
                return
        if node_name == "parallel_weight":
            if node_update.get("jd_weights"):
                progress_callback("Parallel weight assignment complete: JD weights received.")
                return
            progress_callback("Parallel weight assignment running...")
            return
        if node_name == "parallel_extract":
            if node_update.get("extracted_resumes"):
                progress_callback("Parallel resume extraction complete: structured resume data received.")
                return
            progress_callback("Parallel resume extraction running...")
            return
        if node_name == "scoring":
            progress_callback("Now I have both, calling ResumeScoringAgent...")
            return
        if node_name == "explain":
            progress_callback("Scoring complete. Calling Explainability agent...")
            return
        progress_callback(labels.get(node_name, f"Running node: {node_name}"))

    def _extract_response(state_obj: dict) -> str | None:
        """Return best available user-facing response from graph state."""
        resp = state_obj.get("response")
        if isinstance(resp, str) and resp.strip():
            return resp
        msgs = state_obj.get("messages") or []
        if msgs:
            last = msgs[-1]
            if hasattr(last, "content"):
                content = getattr(last, "content", None)
                if isinstance(content, str) and content.strip():
                    return content
            if isinstance(last, dict):
                content = last.get("content")
                if isinstance(content, str) and content.strip():
                    return content
        return None

    try:
        if progress_callback:
            # Stream node-by-node updates for real-time UI status.
            final_state = dict(initial_state)
            for event in graph.stream(initial_state, stream_mode="updates"):
                if isinstance(event, dict):
                    for node_name, node_update in event.items():
                        _emit(str(node_name), node_update if isinstance(node_update, dict) else None)
                        if isinstance(node_update, dict):
                            final_state.update(node_update)
        else:
            final_state = graph.invoke(initial_state)
        response = _extract_response(final_state) or "I could not process that request."

        logger.info(
            f"Graph completed: intent={final_state.get('intent')} "
            f"allowed={final_state.get('allowed')} "
            f"missing={final_state.get('missing_slots')}"
        )
        return response, final_state

    except Exception as exc:
        logger.error(f"Graph execution error: {exc}", exc_info=True)
        return "Something went wrong. Please try again.", initial_state
