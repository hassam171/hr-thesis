"""
Scoring Ground Truth Validator

Checks that scoring_gt.jsonl produced by Claude annotator is valid:
  - All 66 pair_ids present
  - Section scores sum to overall (within 0.05)
  - No section exceeds its assigned weight
  - fit_level matches overall score band
  - No missing required fields

Usage:
    python scripts/tools/validate_scoring_gt.py

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
from pathlib import Path

BASE_DIR   = Path(__file__).resolve().parents[2]
PAIRS_PATH = BASE_DIR / "data" / "ground_truth" / "scoring" / "pairs_manifest.jsonl"
GT_PATH    = BASE_DIR / "data" / "ground_truth" / "scoring" / "scoring_gt.jsonl"

FIT_BANDS = [
    (8.5, 10.0, "Excellent Fit"),
    (7.0,  8.4, "Good Fit"),
    (5.0,  6.9, "Moderate Fit"),
    (3.0,  4.9, "Weak Fit"),
    (0.0,  2.9, "Poor Fit"),
]

REQUIRED_FIELDS = ["pair_id", "resume_id", "jd_id", "scores", "overall",
                   "fit_level", "strengths", "gaps", "reasoning"]
SCORE_KEYS = ["basic_info", "education", "experience", "skills", "self_evaluation"]


def expected_fit(overall: float) -> str:
    for lo, hi, label in FIT_BANDS:
        if lo <= overall <= hi:
            return label
    return "Unknown"


def validate() -> None:
    if not PAIRS_PATH.exists():
        print(f"ERROR: pairs_manifest.jsonl not found. Run select_gt_pairs.py first.")
        return
    if not GT_PATH.exists():
        print(f"ERROR: {GT_PATH} not found. Run Claude annotator first.")
        return

    # Load expected pairs
    expected_pairs: dict[str, dict] = {}
    with open(PAIRS_PATH, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line.strip())
            expected_pairs[p["pair_id"]] = p

    # Load GT records
    gt_records: dict[str, dict] = {}
    parse_errors = []
    with open(GT_PATH, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                pid = rec.get("pair_id", f"MISSING_LINE_{i}")
                gt_records[pid] = rec
            except json.JSONDecodeError as e:
                parse_errors.append(f"Line {i}: {e}")

    print(f"Expected pairs: {len(expected_pairs)}")
    print(f"GT records:     {len(gt_records)}")
    if parse_errors:
        print(f"Parse errors:   {len(parse_errors)}")
        for e in parse_errors:
            print(f"  {e}")
    print()

    errors = []
    warnings = []

    # Check each expected pair
    for pair_id, pair in sorted(expected_pairs.items()):
        if pair_id not in gt_records:
            errors.append(f"MISSING: {pair_id} ({pair['candidate_name']} × {pair['jd_id']})")
            continue

        rec = gt_records[pair_id]
        weights = pair["weights"]

        # Check required fields
        for field in REQUIRED_FIELDS:
            if field not in rec:
                errors.append(f"{pair_id}: missing field '{field}'")

        scores = rec.get("scores", {})
        overall = rec.get("overall", 0.0)

        # Check score keys present
        for key in SCORE_KEYS:
            if key not in scores:
                errors.append(f"{pair_id}: missing scores.{key}")

        # Check no section exceeds weight
        for key in SCORE_KEYS:
            score = scores.get(key, 0.0)
            weight = weights.get(key, 0.0)
            if score > weight + 0.05:
                errors.append(
                    f"{pair_id}: scores.{key}={score} exceeds weight={weight}"
                )

        # Check scores sum to overall
        total = sum(scores.get(k, 0.0) for k in SCORE_KEYS)
        if abs(total - overall) > 0.1:
            errors.append(
                f"{pair_id}: sum(scores)={total:.2f} ≠ overall={overall:.2f}"
            )

        # Check overall ≤ 10
        if overall > 10.05:
            errors.append(f"{pair_id}: overall={overall} exceeds 10.0")

        # Check fit_level
        expected = expected_fit(overall)
        actual = rec.get("fit_level", "")
        if actual != expected:
            warnings.append(
                f"{pair_id}: fit_level='{actual}' expected='{expected}' (overall={overall})"
            )

    # Check for unexpected pair_ids
    for pid in gt_records:
        if pid not in expected_pairs:
            warnings.append(f"UNEXPECTED pair_id in GT: {pid}")

    # Summary
    print("=" * 60)
    if not errors and not warnings:
        print("  ALL CHECKS PASSED")
    else:
        if errors:
            print(f"  ERRORS ({len(errors)}):")
            for e in errors:
                print(f"    ✗ {e}")
        if warnings:
            print(f"  WARNINGS ({len(warnings)}):")
            for w in warnings:
                print(f"    ⚠ {w}")
    print("=" * 60)

    # Statistics
    if gt_records:
        overalls = [r.get("overall", 0.0) for r in gt_records.values()]
        matched = [r.get("overall", 0.0) for pid, r in gt_records.items()
                   if expected_pairs.get(pid, {}).get("pair_type") == "matched"]
        mismatched = [r.get("overall", 0.0) for pid, r in gt_records.items()
                      if expected_pairs.get(pid, {}).get("pair_type") == "mismatched"]

        print(f"\nScore statistics:")
        print(f"  All pairs:    mean={sum(overalls)/len(overalls):.2f}  "
              f"min={min(overalls):.2f}  max={max(overalls):.2f}")
        if matched:
            print(f"  Matched:      mean={sum(matched)/len(matched):.2f}  "
                  f"(expected ~6-9)")
        if mismatched:
            print(f"  Mismatched:   mean={sum(mismatched)/len(mismatched):.2f}  "
                  f"(expected ~1-4)")

        from collections import Counter
        fit_counts = Counter(r.get("fit_level", "?") for r in gt_records.values())
        print(f"\nFit level distribution:")
        for label in ["Excellent Fit", "Good Fit", "Moderate Fit", "Weak Fit", "Poor Fit"]:
            print(f"  {label}: {fit_counts.get(label, 0)}")


if __name__ == "__main__":
    validate()
