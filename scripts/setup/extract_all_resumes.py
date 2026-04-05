"""
Batch Resume Extraction — Process all resumes in data/datasets/resumes/

Walks the entire resumes directory, infers domain and role from folder names,
skips already-extracted files (checks index.json), and saves structured JSONs
to data/extracted_resumes/ mirroring the source folder structure.

Progress is printed to stdout and saved to logs/extract_resumes.log.

Usage:
    python scripts/setup/extract_all_resumes.py
    python scripts/setup/extract_all_resumes.py --limit 10      # first 10 only (testing)
    python scripts/setup/extract_all_resumes.py --domain "it"   # specific domain folder
    python scripts/setup/extract_all_resumes.py --force         # re-extract all (ignore index)

Token estimate: ~2000 tokens per resume × 7 tools = ~14k per resume.
With 361 resumes this is ~5M tokens — run in batches over multiple days.
Use --limit to control how many to process per session.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from src.agents.resume_extractor_agent import get_resume_extractor, EXTRACTED_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

RESUMES_DIR = BASE_DIR / "data" / "datasets" / "resumes"
INDEX_PATH  = EXTRACTED_DIR / "index.json"
DELAY       = 4.0    # seconds between resumes (Groq rate limit)


def load_index() -> set[str]:
    """Return set of already-extracted source_file paths."""
    if not INDEX_PATH.exists():
        return set()
    try:
        data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        return {e["source_file"] for e in data}
    except Exception:
        return set()


def infer_domain_role(path: Path) -> tuple[str | None, str | None]:
    """
    Infer domain and role_applied from folder structure.
    e.g. resumes/Finance CVs/Assistant manager finance/Candidate.pdf
         → domain="Finance", role_applied="Assistant manager finance"
    """
    parts = path.parts
    try:
        idx = next(i for i, p in enumerate(parts) if p.lower() == "resumes")
    except StopIteration:
        return None, None

    domain      = parts[idx + 1] if idx + 1 < len(parts) else None
    role_applied = parts[idx + 2] if idx + 2 < len(parts) else None

    # Normalise domain
    if domain:
        d = domain.lower()
        if "finance" in d:   domain = "Finance"
        elif "hr" in d:      domain = "HR"
        elif "it" in d:      domain = "IT"

    return domain, role_applied


def collect_files(
    resumes_dir: Path,
    domain_filter: str | None,
    already_done: set[str],
    force: bool,
) -> list[Path]:
    files: list[Path] = []
    for ext in ("*.pdf", "*.docx", "*.txt"):
        for f in resumes_dir.rglob(ext):
            if domain_filter:
                # Check if domain folder is anywhere in the path
                if domain_filter.lower() not in str(f).lower():
                    continue
            if not force and str(f) in already_done:
                continue
            files.append(f)
    return sorted(files)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch resume extraction")
    parser.add_argument("--limit",  type=int,  default=None,
                        help="Max resumes to process this session")
    parser.add_argument("--domain", type=str,  default=None,
                        help="Filter to a specific domain folder (e.g. 'it', 'Finance CVs')")
    parser.add_argument("--force",  action="store_true",
                        help="Re-extract already-extracted resumes")
    parser.add_argument("--delay",  type=float, default=DELAY,
                        help=f"Seconds between LLM calls (default: {DELAY})")
    args = parser.parse_args()

    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    already_done = load_index() if not args.force else set()
    all_files    = collect_files(RESUMES_DIR, args.domain, already_done, args.force)

    if args.limit:
        all_files = all_files[:args.limit]

    total = len(all_files)
    if total == 0:
        print("No new resumes to extract. Use --force to re-extract all.")
        return

    print(f"\n{'=' * 60}")
    print(f"  BATCH RESUME EXTRACTION")
    print(f"{'=' * 60}")
    print(f"  Files to process : {total}")
    print(f"  Already done     : {len(already_done)}")
    print(f"  Delay between    : {args.delay}s")
    if args.domain:
        print(f"  Domain filter    : {args.domain}")
    print()

    agent      = get_resume_extractor()
    passed     = 0
    failed     = 0
    flagged    = 0
    total_start = time.monotonic()

    for i, fp in enumerate(all_files):
        domain, role_applied = infer_domain_role(fp)

        print(f"  [{i+1:>3}/{total}] {fp.name[:45]:<45} domain={domain or '?'}")

        if i > 0:
            time.sleep(args.delay)

        try:
            result = agent.run(
                file_path    = fp,
                domain       = domain,
                role_applied = role_applied,
            )
            passed += 1
            if result.flags:
                flagged += 1
            flag_note = f"  ⚠ {len(result.flags)} flag(s)" if result.flags else ""
            print(
                f"         -> {result.completeness:.0f}% complete | "
                f"conf={result.confidence:.2f}({result.confidence_level}){flag_note}"
            )

        except Exception as exc:
            failed += 1
            logger.error(f"FAILED: {fp.name} — {exc}")
            print(f"         -> FAILED: {exc}")

    elapsed = time.monotonic() - total_start

    print(f"\n{'=' * 60}")
    print(f"  DONE")
    print(f"{'=' * 60}")
    print(f"  Processed : {passed}/{total}")
    print(f"  Failed    : {failed}")
    print(f"  Flagged   : {flagged}")
    print(f"  Time      : {elapsed / 60:.1f} min")
    print(f"  Index     : {INDEX_PATH}")
    print()


if __name__ == "__main__":
    main()
