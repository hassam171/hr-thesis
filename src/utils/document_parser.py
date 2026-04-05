"""
Document Parser — PDF, DOCX, TXT → plain text

Shared utility used by the Resume Extractor Agent and any node that needs
to parse an uploaded file before passing text to an LLM.

Extraction strategy for PDFs (two-pass with OCR fallback):
  Pass 1 — PyMuPDF digital text layer (fast, accurate for digital PDFs)
  Pass 2 — OCR fallback via Tesseract (for scanned/image-based PDFs)

  The fallback triggers automatically when Pass 1 returns fewer than
  MIN_CHARS characters — this catches scanned resumes where PyMuPDF finds
  no selectable text layer.

Usage:
    from src.utils.document_parser import extract_text_from_file

    text = extract_text_from_file("/path/to/resume.pdf")

Supported formats:
    .pdf   — PyMuPDF (digital) → Tesseract OCR fallback if needed
    .docx  — python-docx (paragraphs + tables)
    .txt   — plain UTF-8 read

Dependencies:
    pymupdf, python-docx          — always required
    pytesseract, pdf2image, Pillow — only needed for OCR fallback
    Tesseract binary               — must be installed on the OS

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

from pathlib import Path

from src.utils.logger import get_logger

logger = get_logger(__name__)

# If PyMuPDF extracts fewer than this many characters, assume the PDF is
# scanned/image-based and fall back to OCR.
MIN_CHARS = 100


def extract_text_from_file(file_path: str | Path) -> str:
    """
    Extract plain text from a PDF, DOCX, or TXT file.

    For PDFs: tries digital text extraction first; if the result is too
    short (scanned PDF), automatically falls back to Tesseract OCR.

    Returns the extracted text as a single string.
    Raises ValueError for unsupported extensions.
    Raises FileNotFoundError if the file does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(path)
    elif suffix == ".docx":
        return _extract_docx(path)
    elif suffix == ".txt":
        return _extract_txt(path)
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: .pdf, .docx, .txt"
        )


def _extract_pdf(path: Path) -> str:
    """
    Extract text from PDF.

    Pass 1 — PyMuPDF digital text layer (fast).
    Pass 2 — Tesseract OCR fallback if Pass 1 yields < MIN_CHARS chars.
    """
    import fitz  # pymupdf

    text_parts = []
    with fitz.open(str(path)) as doc:
        for page in doc:
            text_parts.append(page.get_text("text"))

    full_text = "\n".join(text_parts).strip()

    if len(full_text) >= MIN_CHARS:
        logger.debug(f"PDF (digital): {path.name} — {len(full_text)} chars")
        return full_text

    # ── OCR fallback ──────────────────────────────────────────────────────────
    logger.info(
        f"PDF text layer thin ({len(full_text)} chars) — "
        f"falling back to OCR for {path.name}"
    )
    ocr_text = _ocr_pdf(path)

    if ocr_text and len(ocr_text) > len(full_text):
        logger.info(f"OCR produced {len(ocr_text)} chars for {path.name}")
        return ocr_text

    # If OCR also failed or produced less, return whatever we have
    logger.warning(
        f"OCR fallback did not improve extraction for {path.name}. "
        f"Returning original {len(full_text)} chars."
    )
    return full_text


def _ocr_pdf(path: Path) -> str:
    """
    Convert PDF pages to images and run Tesseract OCR on each page.

    Requires: pytesseract, pdf2image, Pillow, and the Tesseract binary.
    Returns empty string if any dependency is missing or OCR fails.
    """
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError as e:
        logger.warning(f"OCR dependencies missing ({e}). Install: pip install pytesseract pdf2image")
        return ""

    try:
        # Convert PDF pages to PIL images at 300 DPI for good OCR accuracy
        images = convert_from_path(str(path), dpi=300)
        page_texts = []
        for i, img in enumerate(images):
            text = pytesseract.image_to_string(img, lang="eng")
            page_texts.append(text)
            logger.debug(f"OCR page {i+1}/{len(images)}: {len(text)} chars")

        return "\n".join(page_texts).strip()

    except Exception as e:
        logger.warning(f"OCR failed for {path.name}: {e}")
        return ""


def _extract_docx(path: Path) -> str:
    """Extract text from DOCX using python-docx (paragraphs + table cells)."""
    from docx import Document

    doc = Document(str(path))
    parts = []

    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells if cell.text.strip()
            )
            if row_text:
                parts.append(row_text)

    full_text = "\n".join(parts).strip()
    logger.debug(f"DOCX extracted: {path.name} — {len(full_text)} chars")
    return full_text


def _extract_txt(path: Path) -> str:
    """Read plain text file."""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    logger.debug(f"TXT read: {path.name} — {len(text)} chars")
    return text
