"""
Resume Node — routes HR_EXTRACT_RESUME intent to the ResumeExtractorAgent.

Handles both single and batch extraction. Uploaded files come in through
state["uploaded_files"]. If no files are attached, falls back to any
file paths listed in slots["resume_files"].

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
"""
from __future__ import annotations

from pathlib import Path

from src.agents.resume_extractor_agent import get_resume_extractor
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run(state: AgentState) -> AgentState:
    slots       = state.get("slots", {})
    user_id     = state.get("user_id")
    user_role   = state.get("user_role", "")
    uploaded    = state.get("uploaded_files", [])  # list of file path strings
    domain      = slots.get("domain")
    role_applied = slots.get("role_applied")

    # Collect file paths — uploaded files take priority, then slots
    file_paths: list[Path] = []
    for f in uploaded:
        p = Path(f)
        if p.exists():
            file_paths.append(p)

    for f in slots.get("resume_files", []):
        p = Path(f)
        if p.exists() and p not in file_paths:
            file_paths.append(p)

    if not file_paths:
        state["response"] = (
            "No resume files found. Please upload one or more PDF/DOCX/TXT files."
        )
        state["error"] = "no_files"
        return state

    agent = get_resume_extractor()

    if len(file_paths) == 1:
        # ── single extraction ─────────────────────────────────────────────────
        result = agent.run(
            file_path    = file_paths[0],
            user_id      = user_id,
            domain       = domain,
            role_applied = role_applied,
        )
        response = _format_single_response(result, user_role)
    else:
        # ── batch extraction ──────────────────────────────────────────────────
        results = agent.run_batch(
            file_paths   = file_paths,
            user_id      = user_id,
            domain       = domain,
            role_applied = role_applied,
        )
        response = _format_batch_response(results, user_role)

    state["response"] = response
    state["error"]    = None
    return state


def _format_single_response(result, user_role: str) -> str:
    lines = [
        f"**Resume extracted: {result.candidate_name}**",
        f"Completeness: {result.completeness:.0f}/100",
    ]

    bi = result.sections.get("basic_info", {})
    if bi.get("email"):  lines.append(f"Email: {bi['email']}")
    if bi.get("phone"):  lines.append(f"Phone: {bi['phone']}")
    if bi.get("linkedin"): lines.append(f"LinkedIn: {bi['linkedin']}")

    ed = result.sections.get("education", {})
    degrees = ed.get("degrees", [])
    if degrees:
        d = degrees[0]
        lines.append(f"Education: {d.get('degree','')} {d.get('field','')} — {d.get('institution','')}")

    ex = result.sections.get("experience", {})
    jobs = ex.get("jobs", [])
    if jobs:
        lines.append(f"Experience: {len(jobs)} job(s) listed")
    projects = ex.get("projects", [])
    if projects:
        lines.append(f"Projects: {len(projects)} project(s) listed")

    sk = result.sections.get("skills", {})
    tech = sk.get("technical", [])
    if tech:
        lines.append(f"Skills: {', '.join(tech[:8])}" + (" ..." if len(tech) > 8 else ""))

    se = result.sections.get("self_evaluation", {})
    if se and se.get("text"):
        preview = se["text"][:120].replace("\n", " ")
        lines.append(f"Self-evaluation ({se.get('heading_found','—')}): {preview}...")

    if result.flags:
        lines.append(f"\n**Flags ({len(result.flags)}):**")
        for f in result.flags:
            lines.append(f"  • {f}")

    if user_role in ("DBA", "HR"):
        lines.append(f"\n*Confidence: {result.confidence:.2f} ({result.confidence_level}) "
                     f"| Saved: {Path(result.json_path).name}*")

    return "\n".join(lines)


def _format_batch_response(results, user_role: str) -> str:
    if not results:
        return "No resumes were successfully extracted."

    total        = len(results)
    avg_complete = sum(r.completeness for r in results) / total
    flagged      = sum(1 for r in results if r.flags)

    lines = [
        f"**Batch extraction complete: {total} resume(s)**",
        f"Average completeness: {avg_complete:.0f}/100",
        f"Flagged for review: {flagged}",
        "",
        "**Candidates extracted:**",
    ]

    for r in results:
        flag_note = f" ⚠ {len(r.flags)} flag(s)" if r.flags else ""
        lines.append(
            f"  • {r.candidate_name} — {r.completeness:.0f}% complete{flag_note}"
        )

    if user_role in ("DBA", "HR"):
        lines.append(f"\n*All JSONs saved to data/extracted_resumes/ | Candidates DB updated*")

    return "\n".join(lines)
