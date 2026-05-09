"""
Parallel Weight Node — runs WeightAssignAgent concurrently with parallel_extract_node.

Runs BEFORE scoring_node as part of the parallel fan-out:

    scoring_fanout ──→ parallel_weight_node ──┐
                   └──→ parallel_extract_node ─┴──→ scoring_node

Responsibility:
  - If JD is present → run WeightAssignAgent → store weights in state["jd_weights"]
  - If no JD → store fallback equal weights in state["jd_weights"]
  - scoring_node reads state["jd_weights"] and skips its own weight assignment step

This is the expensive LLM call (3-8 seconds) that now runs in parallel
with PDF text extraction instead of sequentially before it.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import time

from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Fallback weights — used when no JD is provided
# Equal distribution across all 5 sections (sum = 10.0)
FALLBACK_WEIGHTS = {
    "basic_info":      2.0,
    "skills":          2.0,
    "experience":      2.0,
    "education":       2.0,
    "self_evaluation": 2.0,
}

_weight_agent = None


def _get_weight_agent():
    global _weight_agent
    if _weight_agent is None:
        from src.agents.weight_assign_agent import WeightAssignAgent
        _weight_agent = WeightAssignAgent()
    return _weight_agent


def _extract_jd_from_uploads(uploaded_files: list) -> str:
    """Extract JD text from uploaded files that look like a JD."""
    jd_keywords = ["jd", "job", "description", "requirement", "vacancy", "position"]
    texts = []

    for f in uploaded_files:
        name = ""
        data = b""

        # Handle both string paths and dict uploads
        if isinstance(f, dict):
            name = f.get("name", "").lower()
            data = f.get("bytes", b"")
        elif isinstance(f, str):
            name = f.lower()

        # Only process if it looks like a JD
        if not any(kw in name for kw in jd_keywords):
            continue

        if data:
            try:
                import io
                import pdfplumber
                with pdfplumber.open(io.BytesIO(data)) as pdf:
                    pages = [p.extract_text() or "" for p in pdf.pages]
                    texts.append("\n".join(pages))
            except Exception as e:
                logger.warning(f"JD PDF extraction failed: {e}")

    return "\n\n".join(t for t in texts if t.strip())


def run(state: AgentState) -> dict:
    """
    Pre-compute JD weights before scoring.
    Writes state["jd_weights"] and state["parallel_meta"]["weight_source"].
    """
    t0 = time.monotonic()

    slots          = state.get("slots", {})
    uploaded_files = state.get("uploaded_files", []) or []

    # ── get JD text ───────────────────────────────────────────────────────────
    jd_text = slots.get("jd_text", "").strip()

    # Try to extract from uploaded JD file if not in slots
    if not jd_text:
        jd_text = _extract_jd_from_uploads(uploaded_files)

    role_title = slots.get("role_title", "") or slots.get("jd_role", "")

    # ── skip if weights already pre-computed (e.g. cached per-role in eval) ──
    if state.get("jd_weights"):
        elapsed_ms = (time.monotonic() - t0) * 1000
        logger.info("parallel_weight_node: reusing pre-computed jd_weights (skipped LLM call)")
        existing_meta = state.get("parallel_meta") or {}
        existing_meta.update({"weight_source": "pre_computed", "weight_ms": round(elapsed_ms, 1)})
        return {"parallel_meta": existing_meta}

    # ── compute weights ───────────────────────────────────────────────────────
    if jd_text:
        try:
            agent  = _get_weight_agent()
            result = agent.run(jd_text)
            w = result.weights
            weights = {
                "basic_info":      w.basic_info,
                "skills":          w.skills,
                "experience":      w.experience,
                "education":       w.education,
                "self_evaluation": w.self_evaluation,
            }
            source = "weight_agent"
            logger.info(
                f"parallel_weight_node: weights from WeightAgent "
                f"(confidence={result.confidence:.2f}) "
                f"in {(time.monotonic()-t0)*1000:.0f}ms"
            )
        except Exception as exc:
            logger.warning(f"parallel_weight_node: WeightAgent failed ({exc}), using fallback")
            weights = FALLBACK_WEIGHTS.copy()
            source  = "fallback_agent_error"
    else:
        # No JD given — use equal fallback weights
        weights = FALLBACK_WEIGHTS.copy()
        source  = "fallback_no_jd"
        logger.info("parallel_weight_node: no JD found, using fallback equal weights")

    elapsed_ms = (time.monotonic() - t0) * 1000

    # Merge into existing parallel_meta if extract_node already wrote it
    existing_meta = state.get("parallel_meta") or {}
    existing_meta.update({
        "weight_source":    source,
        "weight_ms":        round(elapsed_ms, 1),
        "jd_text_found":    bool(jd_text),
    })

    return {
        "jd_weights":    weights,
        "parallel_meta": existing_meta,
    }
