"""
Parallel Extract Node — extracts and structures resume content before scoring.

Runs BEFORE scoring_node as part of the parallel fan-out:

    scoring_fanout ──→ parallel_weight_node  ──┐
                   └──→ parallel_extract_node ──┴──→ scoring_node

Two-phase extraction (both run here, before scoring):
  Phase 1 — Raw text extraction (PDF/DOCX/TXT → plain text, no LLM, fast)
  Phase 2 — Semantic extraction (plain text → structured 5-section JSON via
             ResumeExtractorAgent, LLM-based)

state["extracted_resumes"] dicts gain two new keys after this node:
  "sections_json"  — JSON string with basic_info/education/experience/skills/self_evaluation
  "completeness"   — 0–100 completeness score from the extractor

sections_json is stored in state["extracted_resumes"] for display and pipeline
evaluation. scoring_node uses raw text (not sections_json) so the scoring agent
receives natural language it was designed for — parse_resume_file short-circuits
on pre_parsed_text to avoid re-running extraction inside the scoring loop.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _run_semantic_extraction(extracted: list[dict]) -> list[dict]:
    """
    Run ResumeExtractorAgent on each raw-extracted resume to produce structured
    sections (basic_info, education, experience, skills, self_evaluation).

    Adds "sections_json" (str | None) and "completeness" (float) to each dict.
    Falls back gracefully — on failure sections_json stays None and scoring uses
    raw text instead (extractor runs inside scoring as a safe fallback).
    """
    try:
        from src.agents.resume_extractor_agent import ResumeExtractorAgent
        extractor = ResumeExtractorAgent()
    except Exception as exc:
        logger.warning(f"parallel_extract_node: could not load ResumeExtractorAgent: {exc}")
        for r in extracted:
            r.setdefault("sections_json", None)
            r.setdefault("completeness", 0.0)
        return extracted

    for resume in extracted:
        name     = resume.get("name", "unknown")
        raw_text = resume.get("text", "")
        if not raw_text.strip():
            resume["sections_json"] = None
            resume["completeness"]  = 0.0
            resume["flags"]         = []
            continue
        try:
            result = extractor.run_from_text(text=raw_text, source_name=name, user_id=1)
            resume["sections_json"] = json.dumps(result.sections, ensure_ascii=False)
            resume["completeness"]  = result.completeness
            resume["flags"]         = result.flags or []
            logger.info(
                f"parallel_extract_node: '{name}' structured — "
                f"completeness={result.completeness:.0f}/100"
            )
        except Exception as exc:
            logger.warning(
                f"parallel_extract_node: ResumeExtractorAgent failed for '{name}': {exc} "
                f"— scoring will use raw text"
            )
            resume["sections_json"] = None
            resume["completeness"]  = 0.0
            resume["flags"]         = []

    return extracted

# Keywords that suggest a file is a JD, not a resume
_JD_KEYWORDS = ["jd", "job", "description", "requirement", "vacancy", "position"]


def _is_jd_file(name: str) -> bool:
    name_lower = name.lower()
    return any(kw in name_lower for kw in _JD_KEYWORDS)


def _extract_pdf(data: bytes) -> str:
    try:
        import io
        import pdfplumber
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = [p.extract_text() or "" for p in pdf.pages]
            return "\n".join(pages)
    except Exception as e:
        logger.warning(f"PDF extraction failed: {e}")
        return ""


def _extract_docx(data: bytes) -> str:
    try:
        import io
        from docx import Document
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception as e:
        logger.warning(f"DOCX extraction failed: {e}")
        return ""


def _extract_txt(data: bytes) -> str:
    try:
        return data.decode("utf-8", errors="ignore")
    except Exception:
        return ""


def _extract_from_path(file_path: str) -> str:
    """Extract text from a file path on disk."""
    p = Path(file_path)
    if not p.exists():
        return ""
    try:
        data = p.read_bytes()
        suffix = p.suffix.lower()
        if suffix == ".pdf":
            return _extract_pdf(data)
        elif suffix in (".docx", ".doc"):
            return _extract_docx(data)
        elif suffix == ".txt":
            return _extract_txt(data)
    except Exception as e:
        logger.warning(f"File extraction failed for {file_path}: {e}")
    return ""


def run(state: AgentState) -> dict:
    """
    Pre-extract resume text from uploaded files before scoring.
    Writes state["extracted_resumes"] as list of:
        {"name": str, "text": str, "file_path": str}

    If extracted_resumes already injected (e.g. by batch eval), skips file I/O.
    """
    t0 = time.monotonic()

    # Skip extraction if caller pre-extracted resumes (e.g. batch eval script).
    # Still run semantic extraction so scoring gets structured sections.
    pre_extracted = state.get("extracted_resumes") or []
    if pre_extracted:
        logger.info(
            f"parallel_extract_node: using {len(pre_extracted)} pre-extracted resume(s) "
            f"— running semantic extraction"
        )
        pre_extracted = _run_semantic_extraction(pre_extracted)
        elapsed_ms = (time.monotonic() - t0) * 1000
        existing_meta = state.get("parallel_meta") or {}
        existing_meta.update({
            "extract_count":  len(pre_extracted),
            "extract_ms":     round(elapsed_ms, 1),
            "extract_source": "pre_extracted",
        })
        return {"extracted_resumes": pre_extracted, "parallel_meta": existing_meta}

    uploaded_files = state.get("uploaded_files", []) or []
    extracted = []

    for f in uploaded_files:
        name      = ""
        data      = b""
        file_path = ""
        text      = ""

        # ── handle dict-style uploads (Streamlit bytes) ───────────────────────
        if isinstance(f, dict):
            name      = f.get("name", "unknown")
            data      = f.get("bytes", b"")
            file_path = f.get("path", "")

            if _is_jd_file(name):
                continue  # skip JD files — only extract resumes

            if not data:
                continue

            suffix = Path(name).suffix.lower()
            if suffix == ".pdf":
                text = _extract_pdf(data)
            elif suffix in (".docx", ".doc"):
                text = _extract_docx(data)
            elif suffix == ".txt":
                text = _extract_txt(data)

        # ── handle string file paths ──────────────────────────────────────────
        elif isinstance(f, str):
            name      = Path(f).name
            file_path = f

            if _is_jd_file(name):
                continue

            text = _extract_from_path(f)

        if text.strip():
            extracted.append({
                "name":      Path(name).stem,   # filename without extension
                "text":      text.strip(),
                "file_path": file_path,
            })
            logger.debug(f"parallel_extract_node: extracted '{name}' ({len(text)} chars)")
        else:
            logger.warning(f"parallel_extract_node: no text extracted from '{name}'")

    raw_elapsed_ms = (time.monotonic() - t0) * 1000
    logger.info(
        f"parallel_extract_node: {len(extracted)} resume(s) raw-extracted "
        f"in {raw_elapsed_ms:.0f}ms — running ResumeExtractorAgent"
    )

    # Run ResumeExtractorAgent on each resume to produce structured 5-section JSON.
    # Adds "sections_json" + "completeness" to each dict.
    # scoring_node reads sections_json so the extractor never runs inside scoring.
    if extracted:
        extracted = _run_semantic_extraction(extracted)

    elapsed_ms = (time.monotonic() - t0) * 1000
    logger.info(
        f"parallel_extract_node: complete in {elapsed_ms:.0f}ms "
        f"(raw={raw_elapsed_ms:.0f}ms + ResumeExtractorAgent)"
    )

    # Merge into existing parallel_meta if weight_node already wrote it
    existing_meta = state.get("parallel_meta") or {}
    existing_meta.update({
        "extract_count": len(extracted),
        "extract_ms":    round(elapsed_ms, 1),
    })

    return {
        "extracted_resumes": extracted if extracted else None,
        "parallel_meta":     existing_meta,
    }
