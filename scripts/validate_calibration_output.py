"""
validate_calibration_output.py

Sanity-checks the Claude-scored calibration JSONL before ingesting into ChromaDB.

Checks:
  1. All 20 expected IDs present (no missing, no duplicates)
  2. All required fields present in every record
  3. section_scores do not exceed their respective weights
  4. overall == sum(section_scores) within tolerance
  5. fit_level matches the overall score band
  6. candidate_summary is non-empty and meaningful (>20 chars)
  7. section_reasoning present for all 5 sections and non-trivial (>20 chars each)
  8. strengths and gaps each have exactly 3 items
  9. weights sum to ~10.0 (matches input file)
 10. Cross-check weights against input JSONL (Claude must not have changed them)

Usage:
    python scripts/validate_calibration_output.py
    python scripts/validate_calibration_output.py --output path/to/output.jsonl
    python scripts/validate_calibration_output.py --output out.jsonl --input inp.jsonl

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_INPUT = ROOT / "data" / "ground_truth" / "scoring" / "scoring_calibration_input.jsonl"
DEFAULT_OUT   = ROOT / "data" / "ground_truth" / "scoring" / "scoring_calibration_output.jsonl"

REQUIRED_FIELDS = [
    "id", "candidate_name", "candidate_summary", "jd_role", "domain",
    "weights", "section_reasoning", "section_scores", "overall",
    "fit_level", "strengths", "gaps",
]

SECTIONS = ["basic_info", "skills", "experience", "education", "self_evaluation"]

FIT_BANDS = [
    (8.5,  "Excellent Fit"),
    (7.0,  "Good Fit"),
    (5.0,  "Moderate Fit"),
    (3.0,  "Weak Fit"),
    (0.0,  "Poor Fit"),
]

# EXPECTED_IDS is derived from the input file at runtime


def expected_fit(overall: float) -> str:
    for threshold, label in FIT_BANDS:
        if overall >= threshold:
            return label
    return "Poor Fit"


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  [FATAL] Line {lineno}: invalid JSON — {e}")
                sys.exit(1)
    return records


def validate(output_path: Path, input_path: Path) -> bool:
    print(f"\n{'='*65}")
    print(f"  Calibration Output Validator")
    print(f"  Output : {output_path}")
    print(f"  Input  : {input_path}")
    print(f"{'='*65}\n")

    if not output_path.exists():
        print(f"[FATAL] Output file not found: {output_path}")
        return False

    if not input_path.exists():
        print(f"[FATAL] Input file not found: {input_path}")
        return False

    # Load both files
    outputs = load_jsonl(output_path)
    inputs  = {r["id"]: r for r in load_jsonl(input_path)}
    EXPECTED_IDS = set(inputs.keys())

    total_checks = 0
    total_errors = 0
    total_warns  = 0

    # ── Check 1: ID coverage ────────────────────────────────────────────────
    print("CHECK 1 — ID coverage")
    found_ids = [r.get("id") for r in outputs]
    seen      = set()
    dupes     = []
    for rid in found_ids:
        if rid in seen:
            dupes.append(rid)
        seen.add(rid)

    missing = EXPECTED_IDS - seen
    extra   = seen - EXPECTED_IDS

    total_checks += 1
    if missing:
        print(f"  [ERROR] Missing IDs: {sorted(missing)}")
        total_errors += 1
    if dupes:
        print(f"  [ERROR] Duplicate IDs: {dupes}")
        total_errors += 1
    if extra:
        print(f"  [WARN]  Unexpected IDs: {sorted(extra)}")
        total_warns += 1
    if not missing and not dupes:
        print(f"  [OK]    All {len(EXPECTED_IDS)} IDs present, no duplicates")

    # ── Per-record checks ────────────────────────────────────────────────────
    print(f"\nCHECK 2-10 — Per-record validation ({len(outputs)} records)")
    print("-" * 65)

    record_errors   = {}
    record_warnings = {}

    for rec in outputs:
        rid    = rec.get("id", "UNKNOWN")
        errors = []
        warns  = []

        # Check 2: required fields
        for field in REQUIRED_FIELDS:
            if field not in rec:
                errors.append(f"missing field '{field}'")

        # Check 3: weights against input
        inp_weights = inputs.get(rid, {}).get("weights", {})
        rec_weights = rec.get("weights", {})
        for sec in SECTIONS:
            iw = inp_weights.get(sec)
            rw = rec_weights.get(sec)
            if iw is not None and rw is not None and abs(iw - rw) > 0.01:
                errors.append(f"weight mismatch for '{sec}': input={iw} output={rw}")

        # Check 4: weights sum to 10.0
        if rec_weights:
            w_sum = sum(rec_weights.get(s, 0) for s in SECTIONS)
            if abs(w_sum - 10.0) > 0.15:
                errors.append(f"weights sum to {w_sum:.2f}, expected ~10.0")

        # Check 5: section_scores within weights
        section_scores = rec.get("section_scores", {})
        for sec in SECTIONS:
            if sec not in section_scores:
                errors.append(f"section_scores missing '{sec}'")
                continue
            score  = section_scores[sec]
            max_w  = rec_weights.get(sec, 99)
            if score < 0:
                errors.append(f"{sec} score is negative: {score}")
            if score > max_w + 0.05:
                errors.append(f"{sec} score {score} exceeds weight {max_w}")
            if not isinstance(score, (int, float)):
                errors.append(f"{sec} score is not a number: {score!r}")

        # Check 6: overall == sum of section_scores
        if section_scores and len(section_scores) == 5:
            computed = round(sum(section_scores.get(s, 0) for s in SECTIONS), 2)
            stated   = rec.get("overall", -1)
            if abs(computed - stated) > 0.11:
                errors.append(f"overall mismatch: stated={stated} computed={computed}")

        # Check 7: fit_level matches band
        stated_fit    = rec.get("fit_level", "")
        overall_score = rec.get("overall", 0)
        expected_fit_ = expected_fit(overall_score)
        if stated_fit != expected_fit_:
            errors.append(f"fit_level '{stated_fit}' does not match band for {overall_score} (expected '{expected_fit_}')")

        # Check 8: candidate_summary non-trivial
        summary = rec.get("candidate_summary", "")
        if not summary or len(summary) < 30:
            errors.append(f"candidate_summary too short or empty: {summary!r}")

        # Check 9: section_reasoning present and non-trivial
        reasoning = rec.get("section_reasoning", {})
        if not isinstance(reasoning, dict):
            errors.append("section_reasoning is not a dict")
        else:
            for sec in SECTIONS:
                r = reasoning.get(sec, "")
                if not r or len(r) < 20:
                    errors.append(f"section_reasoning['{sec}'] too short or empty")

        # Check 10: strengths and gaps have 3 items
        strengths = rec.get("strengths", [])
        gaps      = rec.get("gaps", [])
        if not isinstance(strengths, list) or len(strengths) != 3:
            warns.append(f"strengths should have 3 items, got {len(strengths) if isinstance(strengths, list) else type(strengths)}")
        if not isinstance(gaps, list) or len(gaps) != 3:
            warns.append(f"gaps should have 3 items, got {len(gaps) if isinstance(gaps, list) else type(gaps)}")

        if errors:
            record_errors[rid]   = errors
        if warns:
            record_warnings[rid] = warns

        # Print status line
        overall_val = rec.get("overall", "?")
        fit_val     = rec.get("fit_level", "?")
        candidate   = rec.get("candidate_name", "?")
        status      = "ERROR" if errors else ("WARN" if warns else "OK")
        print(f"  [{status:5s}] {rid}  {candidate:<22}  {overall_val}/10  {fit_val}")

    # ── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  SUMMARY")
    print(f"{'='*65}")

    if record_errors:
        print(f"\n  ERRORS ({len(record_errors)} records):")
        for rid, errs in sorted(record_errors.items()):
            print(f"\n  {rid}:")
            for e in errs:
                print(f"    ✗ {e}")
                total_errors += 1

    if record_warnings:
        print(f"\n  WARNINGS ({len(record_warnings)} records):")
        for rid, warns_ in sorted(record_warnings.items()):
            print(f"\n  {rid}:")
            for w in warns_:
                print(f"    ! {w}")
                total_warns += 1

    passed = total_errors == 0
    print(f"\n  Total errors   : {total_errors}")
    print(f"  Total warnings : {total_warns}")
    print(f"\n  Result: {'PASS — safe to ingest' if passed else 'FAIL — fix errors before ingesting'}")
    print(f"{'='*65}\n")

    if passed and total_warns == 0:
        print("  All checks passed. Run:")
        print(f"    python scripts/ingest_calibration_scores.py --input {output_path}\n")

    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate calibration output JSONL")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUT,
        help="Path to Claude's scored output JSONL"
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT,
        help="Path to the calibration input JSONL (to cross-check weights and IDs)"
    )
    args = parser.parse_args()
    ok = validate(args.output, args.input)
    sys.exit(0 if ok else 1)
