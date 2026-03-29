"""
Weight Assignment Agent — Evaluation

Runs the agent on all 20 test JDs (test_weights.jsonl) and computes:
  • MAE  (Mean Absolute Error)         — average magnitude of deviation
  • ME   (Mean Error)                  — signed bias (over/under assignment)
  • Pearson r                          — ranking consistency with ground truth

Metrics are reported per section and overall, matching the thesis proposal
evaluation framework (Section 7.9.2, Tables 9–11).

Results are saved to:
    evaluations/weight_assignment/results_{timestamp}.json

Usage:
    python scripts/evaluate_weight_agent.py
    python scripts/evaluate_weight_agent.py --limit 5    # quick sanity check

Author: Hassam Kafeel
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Windows console: force UTF-8 so box-drawing chars don't crash
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agents.weight_assign_agent import WeightAssignAgent
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

SECTIONS      = ["basic_info", "skills", "experience", "education", "self_evaluation"]
TEST_FILE     = Config.GROUND_TRUTH_DIR / "test_weights.jsonl"
EVAL_OUT_DIR  = Config.WEIGHT_EVAL_DIR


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


def compute_metrics(
    predicted: list[dict[str, float]],
    ground_truth: list[dict[str, float]],
) -> dict:
    """
    Compute MAE, ME, Pearson r per section and overall.

    Args:
        predicted:    List of weight dicts from the agent.
        ground_truth: List of weight dicts from test_weights.jsonl.

    Returns:
        Nested dict: { section: {mae, me, pearson_r}, "overall": {...} }
    """
    results: dict[str, dict] = {}
    all_pred, all_gt = [], []

    for section in SECTIONS:
        pred_vals = np.array([p[section] for p in predicted])
        gt_vals   = np.array([g[section] for g in ground_truth])

        errors = pred_vals - gt_vals
        mae    = float(np.mean(np.abs(errors)))
        me     = float(np.mean(errors))
        r, _   = pearsonr(pred_vals, gt_vals) if len(pred_vals) > 2 else (float("nan"), None)

        results[section] = {
            "mae":       round(mae, 4),
            "me":        round(me, 4),
            "pearson_r": round(float(r), 4),
        }

        all_pred.extend(pred_vals.tolist())
        all_gt.extend(gt_vals.tolist())

    # Overall
    all_p = np.array(all_pred)
    all_g = np.array(all_gt)
    errors = all_p - all_g
    r_all, _ = pearsonr(all_p, all_g)
    results["overall"] = {
        "mae":       round(float(np.mean(np.abs(errors))), 4),
        "me":        round(float(np.mean(errors)), 4),
        "pearson_r": round(float(r_all), 4),
    }

    return results


def print_metrics_table(metrics: dict, n: int) -> None:
    header = f"{'Section':<22}  {'MAE':>6}  {'ME':>7}  {'Pearson r':>9}"
    print(f"\n── Evaluation Results ({n} JDs) ───────────────────────────────")
    print(header)
    print("─" * 50)

    for section in SECTIONS:
        m = metrics[section]
        bias = "(over)" if m["me"] > 0 else "(under)" if m["me"] < 0 else ""
        print(
            f"  {section:<20}  {m['mae']:>6.4f}  {m['me']:>+7.4f}  {m['pearson_r']:>9.4f}  {bias}"
        )

    print("─" * 50)
    m = metrics["overall"]
    bias = "(over)" if m["me"] > 0 else "(under)" if m["me"] < 0 else ""
    print(
        f"  {'OVERALL':<20}  {m['mae']:>6.4f}  {m['me']:>+7.4f}  {m['pearson_r']:>9.4f}  {bias}"
    )
    print()

    # Interpretation
    r = metrics["overall"]["pearson_r"]
    mae = metrics["overall"]["mae"]
    if r >= 0.90:
        interp = "Excellent ranking consistency"
    elif r >= 0.75:
        interp = "Good ranking consistency"
    elif r >= 0.60:
        interp = "Moderate ranking consistency"
    else:
        interp = "Weak ranking consistency — review prompts"

    print(f"  Interpretation: {interp} (Pearson r = {r:.4f})")
    print(f"  Average error per section: ±{mae:.4f} weight points")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WeightAssignAgent")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Evaluate only first N JDs (default: all 20)",
    )
    args = parser.parse_args()

    print("\n" + "═" * 60)
    print("  WEIGHT ASSIGNMENT AGENT — EVALUATION")
    print("═" * 60)

    # Load test set
    records = load_test_set(limit=args.limit)
    print(f"\n  Test set  : {len(records)} JDs")
    print(f"  Model     : {Config.OLLAMA_MODEL}")
    print(f"  Threshold : {Config.RELEVANCE_THRESHOLD}\n")

    agent = WeightAssignAgent()

    predicted:    list[dict[str, float]] = []
    ground_truth: list[dict[str, float]] = []
    run_log:      list[dict]             = []

    total_start = time.monotonic()

    for i, rec in enumerate(records, 1):
        jd_id = rec["jd_id"]
        print(f"  [{i:02d}/{len(records)}] {jd_id}  {rec['role_title'][:45]}", end="", flush=True)

        try:
            result  = agent.run(rec["jd_text"])
            pred_w  = result.weights.to_dict()
            gt_w    = rec["weights"]

            predicted.append(pred_w)
            ground_truth.append(gt_w)

            per_section_err = {
                s: round(pred_w[s] - gt_w[s], 3) for s in SECTIONS
            }
            print(
                f"  ok  attempts={result.attempts}"
                f"  few_shots={result.few_shots_used}"
                f"  {result.latency_ms:.0f}ms"
            )

            run_log.append({
                "jd_id":          jd_id,
                "role_title":     rec["role_title"],
                "domain":         rec["domain"],
                "seniority":      rec["seniority"],
                "predicted":      pred_w,
                "ground_truth":   gt_w,
                "section_errors": per_section_err,
                "few_shots_used": result.few_shots_used,
                "few_shot_ids":   result.few_shot_ids,
                "attempts":       result.attempts,
                "latency_ms":     round(result.latency_ms, 1),
                "status":         "ok",
            })

        except RuntimeError as exc:
            print(f"  FAILED: {exc}")
            run_log.append({
                "jd_id":   jd_id,
                "status":  "failed",
                "error":   str(exc),
            })

    elapsed = (time.monotonic() - total_start)
    successful = [r for r in run_log if r["status"] == "ok"]
    failed     = [r for r in run_log if r["status"] != "ok"]

    print(f"\n  Completed {len(successful)}/{len(records)} successfully in {elapsed:.1f}s")

    if not predicted:
        print("  No successful predictions — cannot compute metrics.")
        sys.exit(1)

    # Metrics
    metrics = compute_metrics(predicted, ground_truth)
    print_metrics_table(metrics, len(predicted))

    # Save results
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = EVAL_OUT_DIR / f"results_{timestamp}.json"

    output = {
        "metadata": {
            "timestamp":        timestamp,
            "model":            Config.OLLAMA_MODEL,
            "threshold":        Config.RELEVANCE_THRESHOLD,
            "test_set_size":    len(records),
            "successful":       len(successful),
            "failed":           len(failed),
            "total_elapsed_s":  round(elapsed, 1),
        },
        "metrics":  metrics,
        "run_log":  run_log,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {out_path}")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
