"""Slot check node — passes through if all required slots filled, else asks."""
from __future__ import annotations
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run(state: AgentState) -> AgentState:
    missing = state.get("missing_slots", [])

    if missing:
        follow_up = state.get("follow_up") or (
            f"Could you please provide: {', '.join(missing)}?"
        )
        logger.debug(f"slot_check_node: missing={missing}")
        return {**state, "response": follow_up}

    return {**state, "response": None}
