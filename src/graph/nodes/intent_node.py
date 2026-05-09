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
    import time

    last_exc = None
    for attempt in range(3):
        try:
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
                "missing_slots":     [s for s in result.missing_slots if s not in state.get("slots", {})],
                "follow_up":         result.follow_up,
                "error":             None,
            }
        except Exception as exc:
            last_exc = exc
            wait = 8 * (attempt + 1)
            logger.warning(f"intent_node attempt {attempt+1} failed ({exc}); retrying in {wait}s")
            time.sleep(wait)

    # All retries exhausted — default to GENERAL_QUERY so graph continues gracefully
    logger.error(f"intent_node failed after 3 attempts: {last_exc}")
    return {
        **state,
        "intent":            "GENERAL_QUERY",
        "intent_confidence": 0.0,
        "intent_label":      "General Query",
        "slots":             state.get("slots", {}),
        "missing_slots":     [],
        "follow_up":         None,
        "error":             str(last_exc),
    }
