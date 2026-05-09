"""
Shared LangGraph State — flows through every node in the system.

Every current and future agent reads from / writes to this state.
Adding a new module never requires changing existing nodes — they
only read the fields they care about.

Author: Hassam Kafeel
"""

from __future__ import annotations

import operator
from typing import Annotated, Any
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """
    Central state object passed through the LangGraph StateGraph.

    Fields marked Annotated[list, operator.add] are append-only —
    LangGraph merges them automatically across parallel branches.

    Design rules:
      - Nodes READ any field, WRITE only their own output fields
      - `next_node` is set by routing nodes to control graph flow
      - `response` is the final text shown to the user
      - `slots` is a generic dict — each agent reads its own keys
    """

    # ── who is talking ────────────────────────────────────────────────────────
    user_id:    int
    user_name:  str
    user_role:  str          # DBA | HR | Finance | IT | Other

    # ── conversation ─────────────────────────────────────────────────────────
    # Annotated[list, operator.add] = LangGraph appends, never overwrites
    messages:   Annotated[list[dict], operator.add]
    raw_input:  str          # the latest user message, unchanged

    # ── intent classification ─────────────────────────────────────────────────
    intent:           str | None     # Intent enum value
    intent_confidence: float         # 0.0 – 1.0
    intent_label:     str | None     # human-readable label

    # ── authorisation ─────────────────────────────────────────────────────────
    allowed:    bool                 # set by auth_node

    # ── slot filling ──────────────────────────────────────────────────────────
    slots:         dict[str, Any]    # extracted + accumulated slot values
    missing_slots: list[str]         # required slots not yet filled
    follow_up:     str | None        # question to ask user for next slot

    # ── agent outputs ─────────────────────────────────────────────────────────
    # Each agent node writes `response`. The graph returns it to the UI.
    response:   str | None

    # HR pipeline — populated by recruitment nodes
    scored_resumes:   list[dict] | None   # set by scoring_node batch run
    ranked_resumes:   list[dict] | None   # reserved for future ranking node
    bias_report:      dict | None         # set by scoring_node (auto) or bias_node (manual)
    explanation:      str | None          # reserved for future explain node
    agent_output:     dict | None         # generic structured output from any HR agent

    # Finance — populated by finance node
    finance_result:   dict | None

    # Parallel pre-computation — populated by parallel_weight_node and parallel_extract_node
    # before scoring_node runs. scoring_node reads these instead of re-doing the work.
    jd_weights:        dict | None   # {"skills": 3.5, "experience": 4.0, ...}
    extracted_resumes: list | None   # [{"name": str, "text": str, "file_path": str}, ...]
    # structured_resumes — set by semantic_extract_node (ResumeExtractorAgent output).
    # Each entry: {"name": str, "text": str, "sections_json": str, "completeness": float, "file_path": str}
    # scoring_node passes sections_json as resume_text so ResumeExtractorAgent never
    # runs inside the scoring tool loop.
    structured_resumes: list | None
    # parallel_meta is written by BOTH parallel branches — must use a merge reducer
    # so LangGraph combines the two dicts instead of raising InvalidUpdateError.
    parallel_meta: Annotated[dict | None, lambda a, b: {**(a or {}), **(b or {})}]

    # ── error handling ────────────────────────────────────────────────────────
    error:      str | None

    # ── HR correction context (set by chat.py after scoring/weight runs) ────────
    # Persisted in st.session_state between turns; injected here each run.
    # Enables HR_CORRECT_WEIGHTS and HR_CORRECT_SCORES intents.
    last_hr_action: dict | None

    # ── file uploads (set by UI, consumed by HR pipeline nodes) ──────────────
    # Each entry: {"name": str, "bytes": bytes, "type": str}
    uploaded_files: list[dict] | None

    # ── routing control ───────────────────────────────────────────────────────
    # Set by intent_node / slot_check_node to guide conditional edges
    next_node:  str | None
