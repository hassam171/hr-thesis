"""
Scoring Node — Resume Scoring Agent Graph Node

Handles HR_SCORE_WITH_JD and HR_SCORE_WITHOUT_JD intents.

Routing:
  HR_SCORE_WITH_JD    → extract JD requirements, retrieve weights, score sections
  HR_SCORE_WITHOUT_JD → retrieve weights by role title only, then score

Input detection:
  - uploaded_files containing resume → parse_resume_file mode
  - slots["candidate_id"] present    → load_candidate_profile mode
  - multiple resumes                 → run_batch mode

Special case — JD only (no resume):
  If HR uploads only a JD with no resume, redirect to weight agent instead
  of attempting to score. Agent explains and offers weight assignment.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

from typing import Any
import io

from src.agents.resume_scoring_agent import ResumeScoringAgent, ScoringResult
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Singleton — created once, reused across requests
_agent: ResumeScoringAgent | None = None


def _get_agent() -> ResumeScoringAgent:
    global _agent
    if _agent is None:
        _agent = ResumeScoringAgent()
    return _agent


def scoring_node(state: AgentState) -> dict[str, Any]:
    """
    LangGraph node: score one or more resumes.

    Reads from state:
      state["messages"][-1]   — latest user message
      state["user_id"]        — authenticated user id
      state["user_role"]      — user role
      state["slots"]          — extracted slots (jd_text, role_title, etc.)
      state["uploaded_files"] — list of uploaded file paths

    Writes to state:
      state["messages"]       — appends agent response
      state["agent_output"]   — structured ScoringResult(s) as dict(s)
    """
    from langchain_core.messages import AIMessage

    messages     = state.get("messages", [])
    user_id      = state.get("user_id", 1)
    user_role    = state.get("user_role", "HR")
    slots        = state.get("slots", {})
    uploaded     = state.get("uploaded_files", [])
    intent       = state.get("intent", "HR_SCORE_WITH_JD")

    # Chat history can contain either LangChain message objects or plain dicts.
    # Support both to avoid crashes during mixed UI/graph flows.
    last_message = ""
    if messages:
        last = messages[-1]
        if hasattr(last, "content"):
            last_message = getattr(last, "content", "") or ""
        elif isinstance(last, dict):
            last_message = str(last.get("content", "") or "")

    # ── detect what was uploaded ──────────────────────────────────────────────
    # uploaded_files can contain:
    #   1) plain file path strings
    #   2) dicts from UI upload payloads ({name, bytes, ...})
    # scoring_node only needs true paths here; dict payloads are handled upstream
    # by parallel_extract_node and passed as pre_extracted state.
    uploaded_paths: list[str] = []
    for f in uploaded:
        if isinstance(f, str):
            uploaded_paths.append(f)
        elif isinstance(f, dict):
            maybe_path = f.get("path") or f.get("file_path") or f.get("temp_path")
            if isinstance(maybe_path, str):
                uploaded_paths.append(maybe_path)

    resume_files = [
        f for f in uploaded_paths
        if any(f.lower().endswith(ext) for ext in (".pdf", ".docx", ".txt"))
        and not _looks_like_jd(f)
    ]
    jd_files = [
        f for f in uploaded_paths
        if any(f.lower().endswith(ext) for ext in (".pdf", ".docx", ".txt"))
        and _looks_like_jd(f)
    ]

    # ── guard: only one JD per session ───────────────────────────────────────
    if len(jd_files) > 1:
        response = (
            "**One job description per session, please.**\n\n"
            f"I see {len(jd_files)} JD files uploaded. Scoring resumes against multiple "
            "JDs in one go would mix up section weights — each JD has its own weighting "
            "and I can only apply one set of weights per batch.\n\n"
            "Please upload a single JD and the resumes you want scored against it. "
            "To evaluate the same candidates against a different role, start a new session."
        )
        return {
            "messages": messages + [AIMessage(content=response)],
            "response": response,
            "agent_output": {"action": "multi_jd_rejected"},
        }

    jd_text     = (
        slots.get("jd_text", "")
        or _read_jd_file(jd_files[0] if jd_files else "")
        or _extract_jd_text_from_upload_dicts(uploaded)
    )
    role_title  = slots.get("role_title", "") or slots.get("jd_role", "")
    candidate_id = slots.get("candidate_id")

    # ── special case: JD uploaded but no resume ───────────────────────────────
    if jd_files and not resume_files and not candidate_id:
        response = (
            "I see you've uploaded a job description but no resume. "
            "I need at least one resume to score candidates against this JD.\n\n"
            "If you'd like, I can instead **assign section weights** to this JD "
            "so you're ready when resumes arrive. "
            "Would you like me to do that, or please upload a resume to score?"
        )
        return {
            "messages": messages + [AIMessage(content=response)],
            "response": response,
            "agent_output": {"action": "redirect_to_weight_agent", "jd_text": jd_text},
        }

    # ── score-only redirect for HR_SCORE_WITHOUT_JD when no role given ────────
    if intent == "HR_SCORE_WITHOUT_JD" and not role_title and not jd_text:
        response = (
            "To score a resume, I need to know which role you're hiring for "
            "so I can retrieve the appropriate section weights.\n\n"
            "Please tell me the role title (e.g. 'Senior Finance Manager') "
            "or upload the job description."
        )
        return {
            "messages": messages + [AIMessage(content=response)],
            "response": response,
            "agent_output": {"action": "missing_role"},
        }

    agent = _get_agent()

    # ── use pre-extracted resumes if parallel_extract_node already ran ────────
    pre_extracted = state.get("extracted_resumes")
    pre_weights   = state.get("jd_weights")

    if pre_extracted:
        logger.info(
            f"scoring_node: using {len(pre_extracted)} pre-extracted resume(s) "
            f"from parallel_extract_node"
        )

    if pre_weights:
        logger.info(
            f"scoring_node: using pre-computed weights from parallel_weight_node "
            f"(skills={pre_weights.get('skills')}, experience={pre_weights.get('experience')})"
        )

    # ── batch mode: multiple resumes ──────────────────────────────────────────
    if len(resume_files) > 1 or (pre_extracted and len(pre_extracted) > 1):
        # Build resume list with pre-extracted text/sections when available.
        # sections_json (structured 5-section JSON from ResumeExtractorAgent) is
        # preferred over raw text — parse_resume_file short-circuits with it so
        # the extractor never runs inside the scoring tool loop.
        if pre_extracted and len(pre_extracted) > 1:
            resumes = [
                {
                    "file_path": r["file_path"],
                    "name":      r["name"],
                    "text":      r.get("sections_json") or r.get("text", ""),
                }
                for r in pre_extracted
            ]
        else:
            if not jd_text and not role_title:
                response = (
                    f"I found {len(resume_files)} resumes. "
                    "To score them, please provide the job description or role title."
                )
                return {
                    "messages": messages + [AIMessage(content=response)],
                    "response": response,
                    "agent_output": {"action": "missing_jd_for_batch"},
                }
            resumes = [{"file_path": f, "name": _filename(f)} for f in resume_files]

        results = agent.run_batch(
            resumes=resumes,
            jd_text=jd_text or f"Role: {role_title}",
            user_id=user_id,
            user_role=user_role,
            pre_computed_weights=pre_weights,
        )
        scored_dicts = [r.to_dict() for r in results]

        # ── auto-chain: run bias detection when batch >= 2 candidates ─────────
        bias_section = ""
        bias_dict    = None
        if len(results) >= 2:
            try:
                from src.agents.bias_agent import BiasAgent
                from src.graph.nodes.bias_node import _format_bias_response
                bias_agent  = BiasAgent()
                bias_report = bias_agent.run(
                    scored_results=scored_dicts,
                    jd_text=jd_text,
                    jd_role=role_title,
                )
                bias_section = "\n\n---\n\n" + _format_bias_response(bias_report)
                bias_dict    = bias_report.to_dict()
                logger.info(
                    f"Auto-bias complete — fairness={bias_report.fairness_score:.0f} "
                    f"label={bias_report.fairness_label}"
                )
            except Exception as exc:
                logger.warning(f"Auto-bias failed (non-fatal): {exc}")
                bias_section = (
                    "\n\n---\n\n"
                    "_Bias detection could not be completed automatically. "
                    "You can request a manual bias check by saying \"check for bias\"._"
                )

        response = _format_batch_response(results, jd_text, role_title) + bias_section
        return {
            "messages": messages + [AIMessage(content=response)],
            "response": response,
            "scored_resumes": scored_dicts,
            "bias_report":    bias_dict,
            "agent_output": {
                "action":  "batch_scored",
                "results": scored_dicts,
                "count":   len(results),
            },
        }

    # ── single resume mode ────────────────────────────────────────────────────
    file_path = resume_files[0] if resume_files else None

    # Always prefer sections_json from parallel_extract_node; fall back to raw text only
    # if extraction produced nothing (sections_json is None or empty).
    single_pre_text = None
    if pre_extracted and len(pre_extracted) == 1:
        r = pre_extracted[0]
        single_pre_text = r.get("sections_json") or r.get("text") or None
        if not file_path:
            file_path = r.get("file_path") or None

    # Missing-resume guard should pass when we already have extracted text from
    # parallel_extract_node (single_pre_text), even if no local file path exists.
    if not file_path and not candidate_id and not single_pre_text:
        response = (
            "Please upload a resume (PDF, DOCX, or TXT) to score, "
            "or tell me the candidate ID."
        )
        return {
            "messages": messages + [AIMessage(content=response)],
            "response": response,
            "agent_output": {"action": "missing_resume"},
        }

    result = agent.run(
        message=last_message,
        user_id=user_id,
        user_role=user_role,
        candidate_id=candidate_id,
        role_title=role_title or None,
        resume_file_path=file_path,
        resume_text=single_pre_text,
        jd_text=jd_text or None,
        pre_computed_weights=pre_weights,
    )

    response = _format_single_response(result)
    return {
        "messages":    messages + [AIMessage(content=response)],
        "response":    response,
        "scored_resumes": [result.to_dict()],
        "agent_output": {
            "action":      "scored",
            "result":      result.to_dict(),
            "db_id":       result.db_id,
        },
    }


# ── formatting helpers ────────────────────────────────────────────────────────

def _format_single_response(result: ScoringResult) -> str:
    """Format a single scoring result for chat display."""
    bar = "█" * int(result.overall) + "░" * (10 - int(result.overall))
    lines = [
        f"**Resume Scoring — {result.candidate_name}**",
        f"Role: {result.jd_role}",
        f"",
        f"**Overall Score: {result.overall:.1f} / 10.0**  [{bar}]",
        f"Fit Level: **{result.fit_level}**",
        f"",
        f"**Section Breakdown:**",
    ]

    for section, score in result.section_scores.items():
        weight  = result.weights.get(section, 0)
        pct     = int((score / weight * 100)) if weight > 0 else 0
        label   = section.replace("_", " ").title()
        lines.append(f"  • {label:<20} {score:.2f} / {weight:.1f}  ({pct}%)")

    if result.strengths:
        lines += ["", "**Strengths:**"]
        for s in result.strengths[:3]:
            lines.append(f"  ✓ {s}")

    if result.gaps:
        lines += ["", "**Gaps:**"]
        for g in result.gaps[:3]:
            lines.append(f"  ✗ {g}")

    # Always include at least one explanation line, even when strengths/gaps are sparse.
    reasoning = (result.reasoning or "").strip()
    if reasoning:
        one_line = reasoning.splitlines()[0].strip()
        if one_line:
            lines += ["", f"**Explanation:** {one_line}"]

    lines += [
        "",
        f"University tier: {result.university_tier.replace('_', ' ').title()}  |  "
        f"Weights source: {result.jd_match_source.replace('_', ' ')}  |  "
        f"Confidence: {result.confidence_level}",
    ]

    if result.db_id:
        lines.append(
            f"\n*Scoring result saved (id={result.db_id}). "
            f"To correct scores, say: \"correct scoring {result.db_id}\".*"
        )

    return "\n".join(lines)


def _format_batch_response(
    results: list[ScoringResult],
    jd_text: str,
    role_title: str,
) -> str:
    """Format batch scoring results as a ranked table."""
    role = role_title or "provided JD"
    lines = [
        f"**Batch Scoring Complete — {len(results)} candidates ranked for: {role}**",
        "",
        f"{'Rank':<5} {'Candidate':<25} {'Score':>6} {'Fit Level':<18} {'Key Gap'}",
        "-" * 75,
    ]

    for rank, result in enumerate(results, 1):
        gap = result.gaps[0] if result.gaps else "—"
        if len(gap) > 30:
            gap = gap[:27] + "..."
        name = result.candidate_name
        if len(name) > 23:
            name = name[:20] + "..."
        lines.append(
            f"{rank:<5} {name:<25} {result.overall:>5.1f}  "
            f"{result.fit_level:<18} {gap}"
        )

    lines += [
        "",
        f"Top candidate: **{results[0].candidate_name}** ({results[0].overall:.1f}/10 — {results[0].fit_level})",
        "",
        "*All scoring results saved to database. "
        "To see details for a specific candidate, say their name or result ID.*",
    ]
    return "\n".join(lines)


def _looks_like_jd(file_path: str) -> bool:
    """Heuristic: file name suggests it's a JD, not a resume."""
    name = file_path.lower()
    return any(kw in name for kw in ["jd", "job", "description", "requirement", "vacancy"])


def _read_jd_file(file_path: str) -> str:
    """Read JD text from a file path."""
    if not file_path:
        return ""
    try:
        from src.utils.document_parser import extract_text_from_file
        return extract_text_from_file(file_path)
    except Exception:
        return ""


def _extract_jd_text_from_upload_dicts(uploaded_files: list[Any]) -> str:
    """Extract JD text from in-memory uploaded files (dict payloads)."""
    jd_keywords = ["jd", "job", "description", "requirement", "vacancy", "position"]
    texts: list[str] = []

    for f in uploaded_files or []:
        if not isinstance(f, dict):
            continue
        name = str(f.get("name", "")).lower()
        data = f.get("bytes", b"")
        if not data or not any(k in name for k in jd_keywords):
            continue
        try:
            if name.endswith(".pdf"):
                import pdfplumber
                with pdfplumber.open(io.BytesIO(data)) as pdf:
                    pages = [p.extract_text() or "" for p in pdf.pages]
                    txt = "\n".join(pages).strip()
                    if txt:
                        texts.append(txt)
            elif name.endswith(".docx") or name.endswith(".doc"):
                from docx import Document
                doc = Document(io.BytesIO(data))
                txt = "\n".join(p.text for p in doc.paragraphs).strip()
                if txt:
                    texts.append(txt)
            elif name.endswith(".txt"):
                txt = data.decode("utf-8", errors="ignore").strip()
                if txt:
                    texts.append(txt)
        except Exception as exc:
            logger.warning(f"Could not parse uploaded JD '{name}': {exc}")

    return "\n\n".join(texts).strip()


def _filename(path: str) -> str:
    """Extract filename without extension."""
    from pathlib import Path
    return Path(path).stem
