"""
Consistency Evaluation — Weight Assignment Agent

Runs each JD from the test set N times and measures output variance.
Temperature=0.0 means results should be deterministic; any variation
reveals sensitivity to Groq cloud non-determinism or prompt stochasticity.

Metrics per JD:
  • std per section             — standard deviation across N runs
  • max_spread                  — max(section_std) across five sections
  • coefficient of variation    — std / mean per section
  • is_consistent               — True if max_spread < 0.10

Aggregate metrics:
  • % JDs classified as consistent
  • Average max_spread
  • Per-section average std

Results saved to:
    evaluations/weight_assignment/consistency_{N}jds_{M}runs_{timestamp}.json

Usage:
    python scripts/evaluate_consistency.py
    python scripts/evaluate_consistency.py --runs 3 --jds 20
    python scripts/evaluate_consistency.py --zero-shot

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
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

SECTIONS       = ["basic_info", "skills", "experience", "education", "self_evaluation"]
LABELS         = ["Basic Info", "Skills", "Experience", "Education", "Self-Eval"]
TEST_FILE      = Config.GT_WEIGHT_DIR / "test.jsonl"
EVAL_OUT_DIR   = Config.WEIGHT_EVAL_DIR
CONSISTENCY_THRESHOLD = 0.10   # max_spread < this → consistent


def load_test_set(limit: int | None = None) -> list[dict]:
    records = []
    with open(TEST_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if limit:
        records = records[:limit]
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Consistency test for WeightAssignAgent")
    parser.add_argument("--runs",     type=int, default=3,
                        help="Number of repetitions per JD (default: 3)")
    parser.add_argument("--jds",      type=int, default=20,
                        help="Number of JDs to test (default: all 20)")
    parser.add_argument("--zero-shot", action="store_true",
                        help="Disable retrieval — test consistency without few-shots")
    args = parser.parse_args()

    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    records   = load_test_set(limit=args.jds)
    zero_shot = args.zero_shot
    mode_tag  = "zeroshot" if zero_shot else "fewshot"

    print("\n" + "=" * 65)
    print("  WEIGHT ASSIGNMENT AGENT — CONSISTENCY EVALUATION")
    print("=" * 65)
    print(f"\n  JDs        : {len(records)}")
    print(f"  Runs/JD    : {args.runs}")
    print(f"  Mode       : {'ZERO-SHOT' if zero_shot else 'FEW-SHOT (ChromaDB retrieval)'}")
    print(f"  Model      : {Config.GROQ_MODEL}")
    print(f"  Threshold  : max_spread < {CONSISTENCY_THRESHOLD} = consistent")
    print(f"  Total calls: ~{len(records) * args.runs} agent runs\n")

    agent    = WeightAssignAgent()
    results  = []
    call_no  = 0
    total_start = time.monotonic()

    def _save_partial_consistency() -> None:
        if not results:
            return
        EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        p  = EVAL_OUT_DIR / f"consistency_partial_{len(results)}jds_{mode_tag}_{ts}_crash.json"
        with open(p, "w", encoding="utf-8") as fh:
            json.dump({"metadata": {"partial": True}, "results": results}, fh, indent=2)
        print(f"\n  [partial save] {p.name}")

    try:
        for i, rec in enumerate(records):
            jd_id = rec["jd_id"]
            title = rec["role_title"][:40]
            runs: list[dict[str, float]] = []

            print(f"  [{i + 1:02d}/{len(records)}] {jd_id}  {title:<40}", end="", flush=True)

            for run_i in range(1, args.runs + 1):
                call_no += 1
                if call_no > 1:
                    time.sleep(GROQ_DELAY)
                try:
                    result = agent.run(
                        rec["jd_text"],
                        retrieval_threshold=0.0 if zero_shot else None,
                    )
                    runs.append(result.weights.to_dict())
                except RuntimeError as exc:
                    logger.warning(f"Run {run_i} failed for {jd_id}: {exc}")

            if len(runs) < 2:
                print(f"  SKIP (only {len(runs)} successful runs)")
                results.append({
                    "jd_id":      jd_id,
                    "role_title": rec["role_title"],
                    "domain":     rec["domain"],
                    "seniority":  rec["seniority"],
                    "status":     "skipped",
                    "runs":       runs,
                })
                continue

            # ── per-section statistics ────────────────────────────────────────
            std_per = {
                s: round(float(np.std([r[s] for r in runs])), 4)
                for s in SECTIONS
            }
            mean_per = {
                s: round(float(np.mean([r[s] for r in runs])), 4)
                for s in SECTIONS
            }
            cv_per = {
                s: round(std_per[s] / mean_per[s], 4) if mean_per[s] > 0 else 0.0
                for s in SECTIONS
            }
            # Pairwise MAE between runs — reproducibility without using GT
            mae_per = {}
            for s in SECTIONS:
                vals  = [r[s] for r in runs]
                pairs = [(vals[i], vals[j]) for i in range(len(vals)) for j in range(i+1, len(vals))]
                mae_per[s] = round(float(np.mean([abs(a-b) for a,b in pairs])), 4) if pairs else 0.0

            max_spread    = round(max(std_per.values()), 4)
            is_consistent = max_spread < CONSISTENCY_THRESHOLD

            marker = "OK" if is_consistent else "VARIABLE"
            worst  = max(std_per, key=std_per.get)
            print(
                f"  [{marker}]  max_std={max_spread:.4f}  max_mae={max(mae_per.values()):.4f}  "
                f"worst_section={worst}({std_per[worst]:.4f})"
            )

            results.append({
                "jd_id":            jd_id,
                "role_title":       rec["role_title"],
                "domain":           rec["domain"],
                "seniority":        rec["seniority"],
                "status":           "ok",
                "runs":             runs,
                "mean_per_section": mean_per,
                "std_per_section":  std_per,
                "mae_per_section":  mae_per,   # pairwise MAE between runs (no GT)
                "cv_per_section":   cv_per,
                "max_spread":       max_spread,
                "is_consistent":    is_consistent,
            })

    except Exception as exc:
        print(f"\n  UNEXPECTED ERROR: {exc}")
        _save_partial_consistency()
        raise

    elapsed    = time.monotonic() - total_start
    ok_results = [r for r in results if r["status"] == "ok"]

    # ── aggregate metrics ─────────────────────────────────────────────────────
    if ok_results:
        consistent_ct   = sum(1 for r in ok_results if r["is_consistent"])
        consistent_pct  = round(100.0 * consistent_ct / len(ok_results), 1)
        all_max_spreads = [r["max_spread"] for r in ok_results]
        avg_max_spread  = round(float(np.mean(all_max_spreads)), 4)
        per_section_avg_std = {
            s: round(float(np.mean([r["std_per_section"][s] for r in ok_results])), 4)
            for s in SECTIONS
        }
        per_section_max_std = {
            s: round(float(np.max([r["std_per_section"][s] for r in ok_results])), 4)
            for s in SECTIONS
        }
        per_section_avg_mae = {
            s: round(float(np.mean([r["mae_per_section"][s] for r in ok_results])), 4)
            for s in SECTIONS
        }

        # ── overall avg pairwise MAE across all sections ─────────────────────
        all_pairwise_vals = [v for s in SECTIONS for r in ok_results for v in [r["mae_per_section"][s]]]
        overall_pairwise_mae = round(float(np.mean(all_pairwise_vals)), 4)

        variable_ct = len(ok_results) - consistent_ct
        interp = (
            "Fully deterministic" if consistent_pct == 100
            else f"{variable_ct} JD(s) show minor variation (max std >= {CONSISTENCY_THRESHOLD})"
        )

        print(f"\n  Completed {len(ok_results)}/{len(records)} in {elapsed:.1f}s")
        print("\n" + "  " + "=" * 61)
        print("       OUTPUT REPRODUCIBILITY SUMMARY")
        print("  " + "=" * 61)
        print(f"  Reproducibility Rate  : {consistent_pct:5.1f}%  ({consistent_ct}/{len(ok_results)} JDs stable)")
        print(f"  Avg Max-Section Std   : {avg_max_spread:.4f}  (threshold < {CONSISTENCY_THRESHOLD})")
        print(f"  Overall Pairwise MAE  : {overall_pairwise_mae:.4f}  (avg |run_i - run_j| across sections)")
        print(f"  Runs per JD           : {args.runs}  (temperature = 0.0)")
        print(f"  Interpretation        : {interp}")
        print("  " + "-" * 61)
        print(f"  {'Section':<18}  {'Avg Std':>8}  {'Max Std':>8}  {'Pairwise MAE':>14}  {'CV %':>6}")
        print("  " + "-" * 61)
        for s, l in zip(SECTIONS, LABELS):
            mean_w = round(float(np.mean([r["mean_per_section"][s] for r in ok_results])), 4)
            cv_pct = round(100.0 * per_section_avg_std[s] / mean_w, 1) if mean_w > 0 else 0.0
            print(
                f"  {l:<18}  {per_section_avg_std[s]:>8.4f}  {per_section_max_std[s]:>8.4f}"
                f"  {per_section_avg_mae[s]:>14.4f}  {cv_pct:>5.1f}%"
            )
        print("  " + "=" * 61)
    else:
        consistent_ct   = 0
        consistent_pct  = 0.0
        avg_max_spread  = 0.0
        per_section_avg_std = {}
        per_section_max_std = {}

    # ── save ──────────────────────────────────────────────────────────────────
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = EVAL_OUT_DIR / (
        f"consistency_{len(ok_results)}of{len(records)}jds_{args.runs}runs"
        f"_{mode_tag}_{timestamp}.json"
    )

    output = {
        "metadata": {
            "timestamp":       timestamp,
            "model":           Config.GROQ_MODEL,
            "threshold":       Config.RELEVANCE_THRESHOLD,
            "mode":            mode_tag,
            "n_jds":           len(records),
            "n_runs":          args.runs,
            "successful":      len(ok_results),
            "consistency_threshold": CONSISTENCY_THRESHOLD,
            "total_elapsed_s": round(elapsed, 1),
        },
        "aggregate": {
            "consistent_count":              consistent_ct,
            "consistent_pct":                consistent_pct,
            "avg_max_spread":                avg_max_spread,
            "overall_pairwise_mae":          overall_pairwise_mae,
            "per_section_avg_std":           per_section_avg_std,
            "per_section_max_std":           per_section_max_std,
            "per_section_avg_pairwise_mae":  per_section_avg_mae,
        },
        "results": results,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {out_path.name}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
