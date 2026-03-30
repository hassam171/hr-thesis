"""Intent node — classifies message and extracts slots."""
from __future__ import annotations
from src.agents.intent_agent import IntentAgent
from src.graph.state import AgentState
from src.graph.permissions import INTENT_LABELS, Intent
from src.utils.logger import get_logger

logger = get_logger(__name__)
_agent = None


def _get_agent() -> IntentAgent:
    global _agent
    if _agent is None:
        _agent = IntentAgent()
    return _agent


def run(state: AgentState) -> AgentState:
    result = _get_agent().classify(
        message=state["raw_input"],
        role=state["user_role"],
    )
    logger.debug(f"intent_node → {result.intent} ({result.confidence:.2f})")
    return {
        **state,
        "intent":            result.intent,
        "intent_confidence": result.confidence,
        "intent_label":      INTENT_LABELS.get(Intent(result.intent), result.intent),
        "slots":             {**state.get("slots", {}), **result.slots},
        "missing_slots":     result.missing_slots,
        "follow_up":         result.follow_up,
        "error":             None,
    }
