"""
Parallel Extract Node — extracts resume text concurrently with parallel_weight_node.

Runs BEFORE scoring_node as part of the parallel fan-out:

    scoring_fanout ──→ parallel_weight_node  ──┐
                   └──→ parallel_extract_node ──┴──→ scoring_node

Responsibility:
  - Read uploaded resume files from state["uploaded_files"]
  - Extract plain text from each PDF / DOCX / TXT
  - Store in state["extracted_resumes"] as list of dicts
  - scoring_node reads this list instead of re-reading files from disk

This CPU-bound text extraction (1-3 seconds per file) now runs in parallel
with the LLM-based weight assignment instead of sequentially after it.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import time
from pathlib import Path

from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)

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
    """
    t0 = time.monotonic()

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

    elapsed_ms = (time.monotonic() - t0) * 1000
    logger.info(
        f"parallel_extract_node: {len(extracted)} resume(s) extracted "
        f"in {elapsed_ms:.0f}ms"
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
