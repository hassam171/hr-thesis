"""
Validate Ground Truth Weight Assignments

Validates few_shot_weights.jsonl and test_weights.jsonl against the agent rubric:
  basic_info:      0.5 – 1.5
  skills:          2.0 – 4.0
  experience:      2.0 – 5.0
  education:       1.0 – 3.0
  self_evaluation: 0.5 – 1.5
  sum = 10.0 (tolerance ±0.01)

Author: Hassam Kafeel
Usage:
    python scripts/validate_weights.py
    python scripts/validate_weights.py --file few_shot_weights.jsonl
    python scripts/validate_weights.py --file test_weights.jsonl
"""

import json
import argparse
from pathlib import Path
from collections import Counter

VALID_RANGES = {
    "basic_info":      (0.5, 1.5),
    "skills":          (2.0, 4.0),
    "experience":      (2.0, 5.0),
    "education":       (1.0, 3.0),
    "self_evaluation": (0.5, 1.5),
}

BASE_PATH = Path("data/ground_truth/weight_assignment")


def validate_file(filepath: Path) -> bool:
    print(f"\n{'='*65}")
    print(f"  {filepath.name}")
    print(f"{'='*65}")

    if not filepath.exists():
        print(f"  ERROR: File not found: {filepath}")
        return False

    records = []
    with open(filepath, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  ERROR line {i}: invalid JSON — {e}")
                return False

    print(f"  Loaded: {len(records)} records")

    required_fields = ["jd_id", "domain", "seniority", "role_title", "jd_text", "weights", "reasoning"]
    weight_fields = list(VALID_RANGES.keys())

    errors = []
    warnings = []
    passed = 0

    for rec in records:
        jd_id = rec.get("jd_id", "?")

        # Required fields
        missing = [f for f in required_fields if f not in rec]
        if missing:
            errors.append(f"{jd_id}: missing fields {missing}")
            continue

        weights = rec["weights"]

        # All weight keys present
        missing_w = [f for f in weight_fields if f not in weights]
        if missing_w:
            errors.append(f"{jd_id}: missing weight keys {missing_w}")
            continue

        # Sum check
        total = sum(weights[k] for k in weight_fields)
        if abs(total - 10.0) > 0.01:
            errors.append(f"{jd_id}: weights sum to {total:.3f}, expected 10.0")
            continue

        # Range checks
        range_errs = []
        for field, (lo, hi) in VALID_RANGES.items():
            v = weights[field]
            if not (lo - 0.001 <= v <= hi + 0.001):
                range_errs.append(f"{field}={v} (allowed {lo}–{hi})")
        if range_errs:
            errors.append(f"{jd_id}: range violations — {', '.join(range_errs)}")
            continue

        # Reasoning present
        if not rec.get("reasoning", "").strip():
            warnings.append(f"{jd_id}: empty reasoning")

        passed += 1

    # Results
    if errors:
        print(f"\n  ERRORS ({len(errors)}):")
        for e in errors:
            print(f"    x {e}")
    if warnings:
        print(f"\n  WARNINGS ({len(warnings)}):")
        for w in warnings:
            print(f"    ! {w}")

    print(f"\n  Results: {passed}/{len(records)} passed")

    # Distribution summary
    domains  = Counter(r["domain"] for r in records)
    seniority = Counter(r["seniority"] for r in records)
    remote   = sum(1 for r in records if r.get("metadata", {}).get("remote"))

    print(f"\n  Domains   : {dict(domains)}")
    print(f"  Seniority : {dict(seniority)}")
    print(f"  Remote    : {remote}/{len(records)}")

    # Weight variation
    combos = Counter(
        tuple(r["weights"][k] for k in weight_fields)
        for r in records if "weights" in r
    )
    unique = len(combos)
    print(f"  Unique weight combos: {unique}/{len(records)}")
    if unique < len(records) * 0.5:
        warnings.append("Low variation — fewer than 50% unique weight combos")
        print(f"  WARNING: low variation in weight assignments")

    ok = len(errors) == 0
    print(f"\n  {'PASSED' if ok else 'FAILED'}")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Validate ground truth weight files")
    parser.add_argument(
        "--file",
        choices=["few_shot_weights.jsonl", "test_weights.jsonl", "all_jds_weighted.jsonl", "both"],
        default="both",
        help="Which file to validate (default: both split files)",
    )
    args = parser.parse_args()

    files = []
    if args.file == "both":
        files = ["few_shot_weights.jsonl", "test_weights.jsonl"]
    else:
        files = [args.file]

    results = []
    for fname in files:
        results.append(validate_file(BASE_PATH / fname))

    print(f"\n{'='*65}")
    print(f"  OVERALL: {'ALL PASSED' if all(results) else 'SOME FAILED'}")
    print(f"{'='*65}\n")

    if all(results):
        print("  Next step: python scripts/create_embeddings.py")


if __name__ == "__main__":
    main()
