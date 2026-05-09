"""
Consistency Evaluation -- Resume Scoring Agent

Runs each resume+JD pair from the calibration set N times and measures
output variance. WeightAssignAgent is called once per JD; the same
pre-computed weights are passed to all N scoring runs for that pair.

Metrics per pair:
  std per section             -- standard deviation across N runs
  max_spread                  -- max(section_std) across five sections
  coefficient of variation    -- std / mean per section
  is_consistent               -- True if max_spread < 0.10

Aggregate metrics:
  % pairs classified as consistent
  Average max_spread
  Per-section average std

Results saved to:
    evaluations/scoring/consistency_{N}pairs_{M}runs_{mode}_{timestamp}.json

Usage:
    python scripts/evaluation/scoring/evaluate_consistency_scoring.py
    python scripts/evaluation/scoring/evaluate_consistency_scoring.py --runs 5 --jds 5
    python scripts/evaluation/scoring/evaluate_consistency_scoring.py --zero-shot

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System -- Bahria University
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

from src.agents.resume_scoring_agent import ResumeScoringAgent
from src.agents.weight_assign_agent import WeightAssignAgent
from src.utils.config import Config
from src.utils.logger import get_logger

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GROQ_DELAY = Config.GROQ_REQUEST_DELAY

logger = get_logger(__name__)

SECTIONS              = ["basic_info", "skills", "experience", "education", "self_evaluation"]
LABELS                = ["Basic Info", "Skills", "Experience", "Education", "Self-Eval"]
INPUT_FILE            = Config.BASE_DIR / "data" / "ground_truth" / "scoring" / "input.jsonl"
EVAL_OUT_DIR          = Config.SCORING_EVAL_DIR
CONSISTENCY_THRESHOLD = 0.10   # max_spread < this -> consistent

USER_ID   = 1
USER_ROLE = "HR"


def load_pairs(limit: int) -> list[dict]:
    records = []
    with open(INPUT_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    # File has cal_021..cal_050; take first `limit`
    return records[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Consistency test for ResumeScoringAgent")
    parser.add_argument("--runs",      type=int, default=3,
                        help="Number of repetitions per pair (default: 3)")
    parser.add_argument("--jds",       type=int, default=10,
                        help="Number of resume+JD pairs to test (default: 10)")
    parser.add_argument("--zero-shot", action="store_true",
                        help="Disable few-shot retrieval in scoring agent")
    args = parser.parse_args()

    pairs     = load_pairs(limit=args.jds)
    zero_shot = args.zero_shot
    mode_tag  = "zeroshot" if zero_shot else "fewshot"

    print("\n" + "=" * 65)
    print("  RESUME SCORING AGENT -- CONSISTENCY EVALUATION")
    print("=" * 65)
    print(f"\n  Pairs       : {len(pairs)}")
    print(f"  Runs/pair   : {args.runs}")
    print(f"  Mode        : {'ZERO-SHOT' if zero_shot else 'FEW-SHOT (ChromaDB retrieval)'}")
    print(f"  Model       : {Config.GROQ_MODEL}")
    print(f"  Threshold   : max_spread < {CONSISTENCY_THRESHOLD} = consistent")
    print(f"  Total calls : ~{len(pairs) * (args.runs + 1)} agent runs (1 weight + {args.runs} score per pair)\n")

    weight_agent  = WeightAssignAgent()
    scoring_agent = ResumeScoringAgent()
    results       = []
    call_no       = 0
    total_start   = time.monotonic()

    def _save_partial() -> None:
        if not results:
            return
        EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        p  = EVAL_OUT_DIR / f"consistency_partial_{len(results)}pairs_{mode_tag}_{ts}_crash.json"
        with open(p, "w", encoding="utf-8") as fh:
            json.dump({"metadata": {"partial": True}, "results": results}, fh, indent=2)
        print(f"\n  [partial save] {p.name}")

    try:
        for i, rec in enumerate(pairs):
            pair_id    = rec["id"]
            role_title = rec.get("role_title", "Unknown Role")[:40]
            jd_text    = rec["jd_text"]
            resume_text = rec["resume_text"]

            print(f"\n  [{i + 1:02d}/{len(pairs)}] {pair_id}  {role_title:<40}")

            # -- run weight agent once per JD --
            call_no += 1
            if call_no > 1:
                time.sleep(GROQ_DELAY)
            try:
                weight_result = weight_agent.run(jd_text)
                pre_weights   = weight_result.weights.to_dict()
                print(f"    weights OK: {pre_weights}")
            except Exception as exc:
                logger.warning(f"Weight agent failed for {pair_id}: {exc}")
                pre_weights = None
                print(f"    weights FAILED: {exc} -- using agent's internal retrieval")

            # -- run scoring agent N times --
            runs: list[dict[str, float]] = []
            message = f"Score this candidate.\n\nResume:\n{resume_text[:3000]}"

            for run_i in range(1, args.runs + 1):
                call_no += 1
                time.sleep(GROQ_DELAY)
                try:
                    score_result = scoring_agent.run(
                        message=message,
                        user_id=USER_ID,
                        user_role=USER_ROLE,
                        resume_text=resume_text,
                        jd_text=jd_text,
                        zero_shot=zero_shot,
                        pre_computed_weights=pre_weights,
                    )
                    section_scores = score_result.section_scores
                    runs.append({s: float(section_scores.get(s, 0.0)) for s in SECTIONS})
                    print(f"    run {run_i}/{args.runs}: overall={score_result.overall:.2f}")
                except Exception as exc:
                    logger.warning(f"Run {run_i} failed for {pair_id}: {exc}")
                    print(f"    run {run_i}/{args.runs}: FAILED -- {exc}")

            if len(runs) < 2:
                print(f"    SKIP (only {len(runs)} successful run(s))")
                results.append({
                    "pair_id":    pair_id,
                    "role_title": rec.get("role_title", ""),
                    "domain":     rec.get("domain", ""),
                    "status":     "skipped",
                    "runs":       runs,
                })
                continue

            # -- per-section statistics --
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
            max_spread    = round(max(std_per.values()), 4)
            is_consistent = max_spread < CONSISTENCY_THRESHOLD

            marker = "OK" if is_consistent else "VARIABLE"
            worst  = max(std_per, key=std_per.get)
            print(
                f"    [{marker}]  max_std={max_spread:.4f}  "
                f"worst_section={worst}({std_per[worst]:.4f})"
            )

            results.append({
                "pair_id":          pair_id,
                "role_title":       rec.get("role_title", ""),
                "domain":           rec.get("domain", ""),
                "status":           "ok",
                "runs":             runs,
                "mean_per_section": mean_per,
                "std_per_section":  std_per,
                "cv_per_section":   cv_per,
                "max_spread":       max_spread,
                "is_consistent":    is_consistent,
            })

    except Exception as exc:
        print(f"\n  UNEXPECTED ERROR: {exc}")
        _save_partial()
        raise

    elapsed    = time.monotonic() - total_start
    ok_results = [r for r in results if r["status"] == "ok"]

    # -- aggregate metrics --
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

        print(f"\n  Completed {len(ok_results)}/{len(pairs)} in {elapsed:.1f}s")
        print(f"\n  Consistent pairs : {consistent_ct}/{len(ok_results)} ({consistent_pct}%)")
        print(f"  Avg max_spread   : {avg_max_spread:.4f}")
        print(f"\n  {'Section':<18}  {'Avg Std':>8}  {'Max Std':>8}")
        print("  " + "-" * 38)
        for s, lbl in zip(SECTIONS, LABELS):
            print(f"  {lbl:<18}  {per_section_avg_std[s]:>8.4f}  {per_section_max_std[s]:>8.4f}")
    else:
        consistent_ct        = 0
        consistent_pct       = 0.0
        avg_max_spread       = 0.0
        per_section_avg_std  = {}
        per_section_max_std  = {}

    # -- save --
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = EVAL_OUT_DIR / (
        f"consistency_{len(ok_results)}of{len(pairs)}pairs_{args.runs}runs"
        f"_{mode_tag}_{timestamp}.json"
    )

    output = {
        "metadata": {
            "timestamp":              timestamp,
            "model":                  Config.GROQ_MODEL,
            "mode":                   mode_tag,
            "n_pairs":                len(pairs),
            "n_runs":                 args.runs,
            "successful":             len(ok_results),
            "consistency_threshold":  CONSISTENCY_THRESHOLD,
            "input_file":             str(INPUT_FILE),
            "total_elapsed_s":        round(elapsed, 1),
        },
        "aggregate": {
            "consistent_count":     consistent_ct,
            "consistent_pct":       consistent_pct,
            "avg_max_spread":       avg_max_spread,
            "per_section_avg_std":  per_section_avg_std,
            "per_section_max_std":  per_section_max_std,
        },
        "results": results,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {out_path}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
