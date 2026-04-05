"""
Unseen LinkedIn JD Evaluation — Real-World Validation

Runs the Weight Assignment Agent on 3 completely unseen LinkedIn JDs
(not in the training few-shot pool, not in the test set) and compares
agent-predicted weights to manually annotated ground-truth weights.

JDs:
  unseen_01 — Motive, Business Strategy & Operations Analyst II (Data Analytics, mid)
  unseen_02 — Devsinc, Manager People Excellence (HR, senior)
  unseen_03 — Motive, Data Analyst II (Data Analytics, mid)

Workflow:
  1. Run agent on each JD text
  2. Compare predicted vs ground_truth_weights (must be filled in unseen_jds.jsonl)
  3. Save results to:
       evaluations/weight_assignment/unseen_jd_samples/unseen_eval_{timestamp}.json

Usage:
    python scripts/evaluate_unseen_jds.py
    python scripts/evaluate_unseen_jds.py --annotate    # print annotation template only

Author: Hassam Kafeel
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.agents.weight_assign_agent import WeightAssignAgent
from src.utils.config import Config
from src.utils.logger import get_logger

GROQ_DELAY = Config.GROQ_REQUEST_DELAY

logger = get_logger(__name__)

SECTIONS      = ["basic_info", "skills", "experience", "education", "self_evaluation"]
LABELS        = ["Basic Info", "Skills", "Experience", "Education", "Self-Eval"]
UNSEEN_FILE   = Path("evaluations/weight_assignment/unseen_jd_samples/unseen_jds.jsonl")
OUT_DIR       = Path("evaluations/weight_assignment/unseen_jd_samples")


def load_unseen_jds() -> list[dict]:
    records = []
    with open(UNSEEN_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def print_annotation_template(records: list[dict]) -> None:
    """
    Print a blank annotation template for the user to fill in ground-truth weights.
    Each section weight must be between 0.5 and 5.0, total must sum to 10.0.
    """
    print("\n" + "=" * 65)
    print("  GROUND TRUTH ANNOTATION TEMPLATE")
    print("  Fill in weights for each JD. Must sum to exactly 10.0.")
    print("  Scale: 0.5 (minimal) to 5.0 (dominant)")
    print("=" * 65)
    for r in records:
        print(f"\n--- {r['unseen_id']} | {r['company']} | {r['role_title']} ---")
        print(f"    Domain: {r['domain']}  |  Seniority: {r['seniority']}")
        print(f"    Current weights: {r.get('ground_truth_weights')}")
        for s, l in zip(SECTIONS, LABELS):
            print(f"    {l:<16}: ___")
        print(f"    Reasoning: ___________________________________________")
    print()


def run_evaluation(records: list[dict]) -> None:
    """Run agent on all unseen JDs and compare to ground truth."""

    # Check all ground truths are filled
    missing_gt = [r["unseen_id"] for r in records if not r.get("ground_truth_weights")]
    if missing_gt:
        print(f"\nERROR: Ground truth weights not filled in for: {missing_gt}")
        print("Fill in unseen_jds.jsonl then re-run.")
        print("Use --annotate flag to see the annotation template.\n")
        sys.exit(1)

    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("\n" + "=" * 65)
    print("  UNSEEN JD EVALUATION — REAL-WORLD LINKEDIN VALIDATION")
    print("=" * 65)
    print(f"\n  JDs to evaluate : {len(records)}")
    print(f"  Model           : {Config.GROQ_MODEL}")
    print(f"  Threshold       : {Config.RELEVANCE_THRESHOLD}")
    print(f"  Note: These JDs are NOT in the few-shot pool or test set.\n")

    agent   = WeightAssignAgent()
    run_log = []

    total_start = time.monotonic()

    for i, rec in enumerate(records, 1):
        uid   = rec["unseen_id"]
        title = rec["role_title"]
        print(f"  [{i}/{len(records)}] {uid}  {title[:50]}", end="", flush=True)

        if i > 1:
            time.sleep(GROQ_DELAY)

        try:
            result = agent.run(rec["jd_text"])
            pred_w = result.weights.to_dict()
            gt_w   = rec["ground_truth_weights"]

            per_section_err = {
                s: round(pred_w[s] - gt_w[s], 3) for s in SECTIONS
            }
            overall_mae = round(float(np.mean([abs(pred_w[s] - gt_w[s]) for s in SECTIONS])), 4)

            print(
                f"  ok  attempts={result.attempts}"
                f"  conf={result.confidence:.3f}({result.confidence_level})"
                f"  few_shots={result.few_shots_used}"
                f"  MAE={overall_mae}"
                f"  {result.latency_ms:.0f}ms"
                + ("  [NORM]" if result.normalized else "")
            )

            run_log.append({
                "unseen_id":        uid,
                "company":          rec["company"],
                "role_title":       title,
                "domain":           rec["domain"],
                "seniority":        rec["seniority"],
                "source":           rec.get("source", "LinkedIn"),
                "predicted":        pred_w,
                "ground_truth":     gt_w,
                "ground_truth_reasoning": rec.get("ground_truth_reasoning", ""),
                "section_errors":   per_section_err,
                "overall_mae":      overall_mae,
                "few_shots_used":   result.few_shots_used,
                "few_shot_ids":     result.few_shot_ids,
                "attempts":         result.attempts,
                "confidence":       round(result.confidence, 4),
                "confidence_level": result.confidence_level,
                "normalized":       result.normalized,
                "latency_ms":       round(result.latency_ms, 1),
                "status":           "ok",
            })

        except RuntimeError as exc:
            print(f"  FAILED: {exc}")
            run_log.append({
                "unseen_id": uid,
                "status":    "failed",
                "error":     str(exc),
            })

    elapsed    = time.monotonic() - total_start
    successful = [r for r in run_log if r["status"] == "ok"]

    # ── Metrics ───────────────────────────────────────────────────────────────
    print(f"\n  Completed {len(successful)}/{len(records)} in {elapsed:.1f}s")

    if successful:
        print(f"\n  {'JD':<14} {'Domain':<16} {'Seniority':<10} {'MAE':>6}  {'Section errors':>40}")
        print("  " + "-" * 90)
        for r in successful:
            errs = "  ".join(f"{s[:3]}:{r['section_errors'][s]:+.2f}" for s in SECTIONS)
            print(f"  {r['unseen_id']:<14} {r['domain']:<16} {r['seniority']:<10} "
                  f"{r['overall_mae']:>6.4f}  {errs}")

        avg_mae = round(float(np.mean([r["overall_mae"] for r in successful])), 4)
        print(f"\n  Average MAE across {len(successful)} unseen JDs: {avg_mae:.4f}")

        # Per-section summary
        print(f"\n  {'Section':<18}  {'Avg Error':>10}  {'Direction':>12}")
        print("  " + "-" * 45)
        for s, l in zip(SECTIONS, LABELS):
            errors = [r["section_errors"][s] for r in successful]
            avg_err = float(np.mean(errors))
            direction = "over" if avg_err > 0.05 else "under" if avg_err < -0.05 else "neutral"
            print(f"  {l:<18}  {avg_err:>+10.4f}  {direction:>12}")

    # ── Save ──────────────────────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = OUT_DIR / f"unseen_eval_{len(successful)}of{len(records)}jd_{timestamp}.json"

    output = {
        "metadata": {
            "timestamp":       timestamp,
            "model":           Config.GROQ_MODEL,
            "threshold":       Config.RELEVANCE_THRESHOLD,
            "total_jds":       len(records),
            "successful":      len(successful),
            "description":     "Real-world validation on 3 unseen LinkedIn JDs",
            "note":            "These JDs are NOT in the few-shot pool or 20-JD test set",
            "total_elapsed_s": round(elapsed, 1),
        },
        "run_log": run_log,
    }

    if successful:
        output["avg_mae"]        = round(float(np.mean([r["overall_mae"] for r in successful])), 4)
        output["avg_confidence"] = round(float(np.mean([r["confidence"] for r in successful])), 4)
        output["normalized_count"] = sum(1 for r in successful if r.get("normalized"))
        output["per_section_avg"] = {
            s: {
                "avg_error": round(float(np.mean([r["section_errors"][s] for r in successful])), 4),
                "avg_mae":   round(float(np.mean([abs(r["section_errors"][s]) for r in successful])), 4),
            }
            for s in SECTIONS
        }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {out_path.name}")
    print("=" * 65 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agent on unseen LinkedIn JDs")
    parser.add_argument(
        "--annotate", action="store_true",
        help="Print annotation template and exit (do not run agent)",
    )
    args = parser.parse_args()

    records = load_unseen_jds()

    if args.annotate:
        print_annotation_template(records)
        return

    run_evaluation(records)


if __name__ == "__main__":
    main()
