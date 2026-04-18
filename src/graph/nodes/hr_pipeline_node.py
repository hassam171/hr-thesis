"""
HR Pipeline node — routes HR recruitment intents to the correct agent.

Intents handled here:
  HR_JD_WEIGHT_ASSIGN   → WeightAssignAgent (tool-calling, RAG, fully built)
  HR_RANK_RESUMES       → stub (post-scoring ranking)
  HR_EXPLAIN_SCORE      → stub (score explanation)

Intents handled in dedicated nodes (NOT here):
  HR_SCORE_WITH_JD      → scoring_node (auto-chains bias on batch ≥ 2)
  HR_SCORE_WITHOUT_JD   → scoring_node
  HR_EXTRACT_RESUME     → resume_node
  HR_BIAS_CHECK         → bias_node (standalone audit on prior batch)

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
"""
from __future__ import annotations

from src.graph.permissions import Intent
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Lazy-loaded singleton — avoids import cost on startup
_weight_agent = None


def _get_weight_agent():
    global _weight_agent
    if _weight_agent is None:
        from src.agents.weight_assign_agent import WeightAssignAgent
        _weight_agent = WeightAssignAgent()
    return _weight_agent


# ── stub responses for agents not yet fully implemented ──────────────────────
_STUBS: dict[str, str] = {
    Intent.HR_RANK_RESUMES: (
        "**Candidate Ranking**\n\n"
        "Candidates are automatically ranked by overall score when you score a batch. "
        "To re-rank, please run a new batch scoring session by uploading resumes with a JD."
    ),
    Intent.HR_EXPLAIN_SCORE: (
        "**Score Explanation**\n\n"
        "To understand a specific score, please ask: "
        "\"explain the score for [candidate name]\" and I'll retrieve their detailed breakdown.\n"
        "_Full score explanation agent coming in the next phase._"
    ),
}


def run(state: AgentState) -> AgentState:
    intent = state.get("intent", "")
    slots  = state.get("slots", {})

    # ── Weight Assignment — fully operational ─────────────────────────────────
    if intent == Intent.HR_JD_WEIGHT_ASSIGN:
        response, weights_dict = _run_weight_assign(slots, state)
        return {
            **state,
            "response":     response,
            "agent_output": {
                "action":  "weight_assigned",
                "weights": weights_dict,
                "jd_role": slots.get("jd_text", "")[:60] or "Unknown",
                "domain":  slots.get("domain", ""),
            },
        }

    # ── stubs for future agents ───────────────────────────────────────────────
    response = _STUBS.get(intent, "HR pipeline feature not yet available.")
    logger.debug(f"hr_pipeline_node stub: intent={intent}")
    return {**state, "response": response}


def _run_weight_assign(slots: dict, state: AgentState) -> tuple[str, dict]:
    """
    Run the WeightAssignAgent on a JD provided via text or uploaded file.
    Returns (formatted markdown response, weights dict) for the chat UI and correction tracking.
    """
    jd_input_type = slots.get("jd_input_type", "text")
    jd_text       = slots.get("jd_text", "").strip()
    uploaded_files = state.get("uploaded_files") or []

    # ── resolve JD text ───────────────────────────────────────────────────────
    if not jd_text and jd_input_type in ("pdf", "pdf_single", "pdf_bulk"):
        jd_text = _extract_text_from_uploads(uploaded_files)

    if not jd_text:
        return (
            "**JD Weight Assignment**\n\n"
            "Please provide the job description. You can:\n"
            "- Paste the JD text directly in the chat, or\n"
            "- Upload a PDF using the 📎 attachment panel above.\n\n"
            "_Example: 'assign weights for this JD: [paste text here]'_",
            {},
        )

    # ── run agent ─────────────────────────────────────────────────────────────
    try:
        agent  = _get_weight_agent()
        result = agent.run(jd_text)
        w      = result.weights

        conf_emoji = {
            "very_high": "🟢", "high": "🟢",
            "medium": "🟡",
            "low": "🔴", "very_low": "🔴",
        }.get(result.confidence_level, "⚪")

        response = (
            f"**JD Weight Assignment Complete**\n\n"
            f"| Section | Weight |\n"
            f"|---|---|\n"
            f"| Basic Info | {w.basic_info} |\n"
            f"| Skills | {w.skills} |\n"
            f"| Experience | {w.experience} |\n"
            f"| Education | {w.education} |\n"
            f"| Self-Evaluation | {w.self_evaluation} |\n"
            f"| **Total** | **{w.basic_info + w.skills + w.experience + w.education + w.self_evaluation:.1f}** |\n\n"
            f"{conf_emoji} Confidence: **{result.confidence_level}** "
            f"({result.confidence:.2f})  "
            f"· {result.few_shots_used} similar JD(s) retrieved"
        )

        if result.normalized:
            response += (
                "\n\n⚠️ _Output was normalised — weights adjusted to meet constraints. "
                "Consider reviewing manually._"
            )

        weights_dict = {
            "basic_info":      w.basic_info,
            "skills":          w.skills,
            "experience":      w.experience,
            "education":       w.education,
            "self_evaluation": w.self_evaluation,
        }
        logger.info(
            f"hr_pipeline_node: weight assign done "
            f"confidence={result.confidence:.3f} "
            f"few_shots={result.few_shots_used}"
        )
        return response, weights_dict

    except Exception as exc:
        logger.error(f"WeightAssignAgent error: {exc}", exc_info=True)
        return (
            f"**Weight assignment failed.**\n\n"
            f"Error: {exc}\n\n"
            "_Please try again or check the system logs._",
            {},
        )


def _extract_text_from_uploads(files: list[dict]) -> str:
    """
    Extract plain text from uploaded PDF files.
    Returns concatenated text, or empty string if extraction fails.
    """
    if not files:
        return ""

    texts = []
    for f in files:
        name  = f.get("name", "")
        data  = f.get("bytes", b"")
        ftype = f.get("type", "")

        if not data:
            continue

        if name.lower().endswith(".pdf") or "pdf" in ftype:
            try:
                import io
                import pdfplumber
                with pdfplumber.open(io.BytesIO(data)) as pdf:
                    pages = [p.extract_text() or "" for p in pdf.pages]
                    texts.append("\n".join(pages))
            except Exception as exc:
                logger.warning(f"PDF extraction failed for {name}: {exc}")

        elif name.lower().endswith((".docx", ".doc")):
            try:
                import io
                from docx import Document
                doc   = Document(io.BytesIO(data))
                texts.append("\n".join(p.text for p in doc.paragraphs))
            except Exception as exc:
                logger.warning(f"DOCX extraction failed for {name}: {exc}")

    return "\n\n".join(t for t in texts if t.strip())
