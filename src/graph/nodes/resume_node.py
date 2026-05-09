"""
Resume Node — routes HR_EXTRACT_RESUME intent to the ResumeExtractorAgent.

Handles both single and batch extraction. Uploaded files come in through
state["uploaded_files"]. If no files are attached, falls back to any
file paths listed in slots["resume_files"].

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
"""
from __future__ import annotations

import io
from pathlib import Path

from src.agents.resume_extractor_agent import get_resume_extractor
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run(state: AgentState) -> AgentState:
    slots       = state.get("slots", {})
    user_id     = state.get("user_id")
    user_role   = state.get("user_role", "")
    uploaded    = state.get("uploaded_files", [])  # list of file paths or dict uploads
    domain      = slots.get("domain")
    role_applied = slots.get("role_applied")

    # Collect file paths — uploaded files take priority, then slots
    file_paths: list[Path] = []
    uploaded_texts: list[tuple[str, str]] = []  # (source_name, text)
    for f in uploaded:
        if isinstance(f, str):
            p = Path(f)
            if p.exists():
                file_paths.append(p)
        elif isinstance(f, dict):
            name = f.get("name", "uploaded_resume")
            data = f.get("bytes", b"")
            text = _extract_text_from_upload_bytes(name, data)
            if text.strip():
                uploaded_texts.append((name, text))

    for f in slots.get("resume_files", []):
        p = Path(f)
        if p.exists() and p not in file_paths:
            file_paths.append(p)

    if not file_paths and not uploaded_texts:
        state["response"] = (
            "No resume files found. Please upload one or more PDF/DOCX/TXT files."
        )
        state["error"] = "no_files"
        return state

    agent = get_resume_extractor()

    if len(file_paths) == 1 and not uploaded_texts:
        # ── single extraction ─────────────────────────────────────────────────
        result = agent.run(
            file_path    = file_paths[0],
            user_id      = user_id,
            domain       = domain,
            role_applied = role_applied,
        )
        response = _format_single_response(result, user_role)
    elif file_paths:
        # ── batch extraction ──────────────────────────────────────────────────
        results = agent.run_batch(
            file_paths   = file_paths,
            user_id      = user_id,
            domain       = domain,
            role_applied = role_applied,
        )
        response = _format_batch_response(results, user_role)
    elif len(uploaded_texts) == 1:
        source_name, text = uploaded_texts[0]
        result = agent.run_from_text(
            text=text,
            source_name=source_name,
            user_id=user_id,
            domain=domain,
            role_applied=role_applied,
        )
        response = _format_single_response(result, user_role)
    else:
        results = []
        for source_name, text in uploaded_texts:
            results.append(
                agent.run_from_text(
                    text=text,
                    source_name=source_name,
                    user_id=user_id,
                    domain=domain,
                    role_applied=role_applied,
                )
            )
        response = _format_batch_response(results, user_role)

    state["response"] = response
    state["error"]    = None
    return state


def _extract_text_from_upload_bytes(name: str, data: bytes) -> str:
    suffix = Path(name).suffix.lower()
    try:
        if suffix == ".pdf":
            import pdfplumber
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                return "\n".join((p.extract_text() or "") for p in pdf.pages)
        if suffix in (".docx", ".doc"):
            from docx import Document
            doc = Document(io.BytesIO(data))
            return "\n".join(p.text for p in doc.paragraphs)
        if suffix == ".txt":
            return data.decode("utf-8", errors="ignore")
    except Exception as exc:
        logger.warning(f"resume_node: upload parse failed for '{name}': {exc}")
    return ""


def _format_single_response(result, user_role: str) -> str:
    """
    Full section-wise output (matches saved JSON). Earlier we only showed a short
    preview; HR requests like "structured extracted sections" need the complete view.
    """
    lines: list[str] = [
        f"**Resume extracted: {result.candidate_name}**",
        f"Completeness: {result.completeness:.0f}/100",
        "",
        "*Same structured data is saved as JSON (see footer). Below is the full section text for chat review.*",
        "",
    ]

    bi = result.sections.get("basic_info") or {}
    lines.append("### Basic info")
    _bi_start = len(lines)
    for key in ("name", "email", "phone", "location", "linkedin", "github"):
        val = bi.get(key)
        if val:
            lines.append(f"- **{key.replace('_', ' ').title()}:** {val}")
    portfolio = bi.get("portfolio") or []
    if portfolio:
        lines.append("- **Portfolio:**")
        for url in portfolio:
            lines.append(f"  - {url}")
    if len(lines) == _bi_start:
        lines.append("- *(no basic_info fields)*")

    ed = result.sections.get("education") or {}
    lines.extend(["", "### Education"])
    for d in ed.get("degrees") or []:
        parts = [
            d.get("degree"),
            d.get("field"),
            d.get("institution"),
            d.get("year"),
        ]
        head = " — ".join(p for p in parts if p)
        lines.append(f"- **{head or 'Degree'}**")
        if d.get("gpa"):
            lines.append(f"  - GPA: {d['gpa']}")
        if d.get("thesis_title"):
            lines.append(f"  - Thesis / FYP: {d['thesis_title']}")
    for c in ed.get("certifications") or []:
        nm, iss, yr = c.get("name"), c.get("issuer"), c.get("year")
        tail = " — ".join(x for x in (iss, yr) if x)
        lines.append(f"- **Certification:** {nm}" + (f" ({tail})" if tail else ""))
    for course in ed.get("courses") or []:
        lines.append(f"- **Course:** {course}")
    for pub in ed.get("publications") or []:
        t, v, y = pub.get("title"), pub.get("venue"), pub.get("year")
        lines.append(f"- **Publication:** {t}" + (f" — {v}" if v else "") + (f" ({y})" if y else ""))
    if not any(
        [
            ed.get("degrees"),
            ed.get("certifications"),
            ed.get("courses"),
            ed.get("publications"),
        ]
    ):
        lines.append("- *(no education entries)*")

    ex = result.sections.get("experience") or {}
    lines.extend(["", "### Experience"])
    for job in ex.get("jobs") or []:
        title = job.get("title", "Role")
        company = job.get("company", "")
        period = " — ".join(
            x for x in (job.get("start"), job.get("end")) if x
        )
        jtype = job.get("type", "")
        meta = " | ".join(x for x in (period, jtype) if x)
        lines.append(f"- **{title}** — *{company}*" + (f" ({meta})" if meta else ""))
        for b in job.get("bullets") or []:
            lines.append(f"  - {b}")
    for proj in ex.get("projects") or []:
        name = proj.get("name", "Project")
        lines.append(f"- **Project: {name}**")
        if proj.get("tech_stack"):
            lines.append(f"  - Tech: {', '.join(proj['tech_stack'])}")
        if proj.get("description"):
            lines.append(f"  - {proj['description']}")
        ctx = proj.get("context")
        dur = proj.get("duration")
        meta_bits = []
        if ctx:
            meta_bits.append(f"context: {ctx}")
        if dur:
            meta_bits.append(f"duration: {dur}")
        if meta_bits:
            lines.append("  - " + " | ".join(meta_bits))
    if not (ex.get("jobs") or ex.get("projects")):
        lines.append("- *(no experience entries)*")

    sk = result.sections.get("skills") or {}
    lines.extend(["", "### Skills"])
    for label, key in (
        ("Technical", "technical"),
        ("Tools", "tools"),
        ("Soft", "soft"),
        ("Languages", "languages"),
    ):
        items = sk.get(key) or []
        if items:
            lines.append(f"- **{label}:** {', '.join(str(x) for x in items)}")
    if not any(sk.get(k) for k in ("technical", "tools", "soft", "languages")):
        lines.append("- *(no skills lists)*")

    se = result.sections.get("self_evaluation") or {}
    lines.extend(["", "### Self-evaluation"])
    if se.get("text"):
        heading = se.get("heading_found") or "Summary"
        lines.append(f"*Heading in CV: {heading}*")
        lines.append("")
        lines.append(se["text"].strip())
    else:
        lines.append("- *(no objective / summary paragraph found)*")

    if result.flags:
        lines.extend(["", f"**Flags ({len(result.flags)}):**"])
        for flag in result.flags:
            lines.append(f"- {flag}")

    if user_role in ("DBA", "HR"):
        jp = Path(result.json_path)
        lines.extend(
            [
                "",
                f"*Confidence: {result.confidence:.2f} ({result.confidence_level}) | "
                f"Saved JSON (same sections, for pipelines / thesis): `{jp.as_posix()}`*",
            ]
        )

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
