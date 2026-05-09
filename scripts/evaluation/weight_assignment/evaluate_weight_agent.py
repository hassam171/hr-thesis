"""
Weight Assignment Agent — Evaluation

Runs the agent on all 20 test JDs (test_weights.jsonl) and computes:
  • MAE  (Mean Absolute Error)         — average magnitude of deviation
  • ME   (Mean Error)                  — signed bias (over/under assignment)
  • Pearson r                          — ranking consistency with ground truth

Metrics are reported:
  - Per section and overall
  - Per domain (mern_stack / python / computer_vision / hr / finance)
  - Per seniority (entry / mid / senior)
  - By few-shot domain match quality (all same-domain vs cross-domain)

Results are saved to:
    evaluations/weight_assignment/weight_eval_{N}of{total}jd_{model}_{timestamp}.json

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

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.agents.weight_assign_agent import WeightAssignAgent
from src.utils.config import Config
from src.utils.logger import get_logger

GROQ_DELAY = Config.GROQ_REQUEST_DELAY   # between agent calls, prevents rate-limit

logger = get_logger(__name__)

SECTIONS       = ["basic_info", "skills", "experience", "education", "self_evaluation"]
TEST_FILE      = Config.GT_WEIGHT_DIR / "test.jsonl"
FEW_SHOT_FILE  = Config.GT_WEIGHT_DIR / "few_shots.jsonl"
EVAL_OUT_DIR   = Config.WEIGHT_EVAL_DIR


def load_fewshot_domain_map() -> dict[str, str]:
    """
    Returns {jd_id: domain} for every record in few_shot_weights.jsonl.
    Used to determine whether retrieved few-shots share the test JD's domain.
    """
    mapping: dict[str, str] = {}
    with open(FEW_SHOT_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                mapping[rec["jd_id"]] = rec["domain"]
    return mapping


def load_test_set(
    limit: int | None = None,
    offset: int = 0,
    ids: list[str] | None = None,
) -> list[dict]:
    records = []
    with open(TEST_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if ids:
        id_set  = set(ids)
        records = [r for r in records if r["jd_id"] in id_set]
        return records
    if offset:
        records = records[offset:]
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


def compute_domain_metrics(run_log: list[dict]) -> dict:
    """
    Groups successful run_log entries by domain and computes MAE/ME/Pearson r.
    Returns: {domain: {"n": int, "metrics": {section: {mae, me, pearson_r}}}}
    """
    from collections import defaultdict
    groups: dict[str, list[dict]] = defaultdict(list)
    for entry in run_log:
        if entry["status"] == "ok":
            groups[entry["domain"]].append(entry)

    result = {}
    for domain, entries in sorted(groups.items()):
        if len(entries) < 2:
            logger.warning("Domain '%s' has only %d entry — skipping metrics.", domain, len(entries))
            continue
        result[domain] = {
            "n":       len(entries),
            "metrics": compute_metrics(
                [e["predicted"]    for e in entries],
                [e["ground_truth"] for e in entries],
            ),
        }
    return result


def compute_seniority_metrics(run_log: list[dict]) -> dict:
    """
    Groups successful run_log entries by seniority and computes MAE/ME/Pearson r.
    Returns: {seniority: {"n": int, "metrics": {section: {mae, me, pearson_r}}}}
    """
    from collections import defaultdict
    groups: dict[str, list[dict]] = defaultdict(list)
    for entry in run_log:
        if entry["status"] == "ok":
            groups[entry["seniority"]].append(entry)

    result = {}
    for seniority in ["entry", "mid", "senior"]:
        entries = groups.get(seniority, [])
        if len(entries) < 2:
            logger.warning("Seniority '%s' has only %d entries — skipping.", seniority, len(entries))
            continue
        result[seniority] = {
            "n":       len(entries),
            "metrics": compute_metrics(
                [e["predicted"]    for e in entries],
                [e["ground_truth"] for e in entries],
            ),
        }
    return result


def compute_fewshot_quality_metrics(
    run_log: list[dict],
    fewshot_domain_map: dict[str, str],
) -> dict:
    """
    Splits successful entries into:
      full_match   — all retrieved few-shots share the test JD's domain
      partial_match — at least one retrieved few-shot is from a different domain

    Zero-shot entries (no few_shot_ids) are excluded from both groups.

    Returns per-group: n, description, overall_mae, per_section_mae.
    """
    full_match: list[dict]    = []
    partial_match: list[dict] = []

    for entry in run_log:
        if entry["status"] != "ok":
            continue
        few_shot_ids: list[str] = entry.get("few_shot_ids") or []
        if not few_shot_ids:
            continue  # zero-shot: excluded from quality comparison
        test_domain = entry["domain"]
        all_same = all(
            fewshot_domain_map.get(fsid) == test_domain
            for fsid in few_shot_ids
        )
        if all_same:
            full_match.append(entry)
        else:
            partial_match.append(entry)

    def _overall_mae(entries: list[dict]) -> float | None:
        if not entries:
            return None
        errors = [
            abs(e["predicted"][s] - e["ground_truth"][s])
            for e in entries
            for s in SECTIONS
        ]
        return round(float(np.mean(errors)), 4)

    def _per_section_mae(entries: list[dict]) -> dict[str, float | None]:
        if not entries:
            return {s: None for s in SECTIONS}
        return {
            s: round(float(np.mean([
                abs(e["predicted"][s] - e["ground_truth"][s]) for e in entries
            ])), 4)
            for s in SECTIONS
        }

    return {
        "full_match": {
            "n":               len(full_match),
            "description":     "All retrieved few-shots are from the same domain as the test JD",
            "overall_mae":     _overall_mae(full_match),
            "per_section_mae": _per_section_mae(full_match),
        },
        "partial_match": {
            "n":               len(partial_match),
            "description":     "At least one retrieved few-shot is from a different domain (cross-domain)",
            "overall_mae":     _overall_mae(partial_match),
            "per_section_mae": _per_section_mae(partial_match),
        },
    }


def compute_confidence_mae_table(run_log: list[dict]) -> dict:
    """
    Groups successful entries by confidence_level and computes average MAE per group.
    Tests the hypothesis: higher confidence → lower MAE.

    Returns:
        {confidence_level: {"n": int, "avg_mae": float, "avg_confidence": float}}
    """
    from collections import defaultdict
    groups: dict[str, list[dict]] = defaultdict(list)
    for entry in run_log:
        if entry["status"] == "ok":
            groups[entry["confidence_level"]].append(entry)

    order = ["very_high", "high", "medium", "low", "very_low"]
    result = {}
    for level in order:
        entries = groups.get(level, [])
        if not entries:
            continue
        maes = [
            float(np.mean([abs(e["predicted"][s] - e["ground_truth"][s]) for s in SECTIONS]))
            for e in entries
        ]
        result[level] = {
            "n":              len(entries),
            "avg_mae":        round(float(np.mean(maes)), 4),
            "avg_confidence": round(float(np.mean([e["confidence"] for e in entries])), 4),
        }
    return result


def run_consistency_test(
    records: list[dict],
    agent: "WeightAssignAgent",
    n_runs: int = 3,
    n_jds: int = 4,
    zero_shot: bool = False,
) -> dict:
    """
    Re-run the first `n_jds` JDs `n_runs` times each and measure weight variance.

    Temperature=0.0 means the model should be deterministic for identical inputs.
    Any variation reveals sensitivity to non-determinism in the Groq API or prompt
    assembly differences.

    Returns:
        {
            "n_jds": int, "n_runs": int,
            "results": [
                {
                    "jd_id": str,
                    "role_title": str,
                    "runs": [ {weights dict} * n_runs ],
                    "std_per_section": {section: float},
                    "max_spread":      float,   # max(section_std) across sections
                    "is_consistent":   bool,    # True if max_spread < 0.10
                }
            ],
            "overall_avg_std": float,
            "consistent_pct":  float,
        }
    """
    sample   = records[:n_jds]
    results  = []
    all_stds = []

    print(f"\n  Consistency test: {n_jds} JDs x {n_runs} runs each")
    print("  " + "-" * 55)

    for rec in sample:
        jd_id = rec["jd_id"]
        runs:  list[dict[str, float]] = []

        for run_i in range(1, n_runs + 1):
            if run_i > 1 or (rec != sample[0]):
                time.sleep(GROQ_DELAY)
            try:
                result = agent.run(
                    rec["jd_text"],
                    retrieval_threshold=0.0 if zero_shot else None,
                )
                runs.append(result.weights.to_dict())
            except RuntimeError:
                pass  # skip failed runs

        if len(runs) < 2:
            continue

        std_per = {
            s: round(float(np.std([r[s] for r in runs])), 4)
            for s in SECTIONS
        }
        # Pairwise MAE between runs (measures reproducibility without using GT)
        mae_per = {}
        for s in SECTIONS:
            vals   = [r[s] for r in runs]
            pairs  = [(vals[i], vals[j]) for i in range(len(vals)) for j in range(i+1, len(vals))]
            mae_per[s] = round(float(np.mean([abs(a - b) for a, b in pairs])), 4) if pairs else 0.0

        max_spread = round(max(std_per.values()), 4)
        is_ok      = max_spread < 0.10

        all_stds.append(max_spread)
        results.append({
            "jd_id":           jd_id,
            "role_title":      rec["role_title"][:45],
            "runs":            runs,
            "std_per_section": std_per,
            "mae_per_section": mae_per,   # pairwise MAE between repeated runs
            "max_spread":      max_spread,
            "is_consistent":   is_ok,
        })

        marker = "OK" if is_ok else "VARIABLE"
        print(
            f"  {jd_id:<12} {rec['role_title'][:28]:<28}"
            f"  max_std={max_spread:.4f}  [{marker}]"
        )

    if not results:
        return {"n_jds": n_jds, "n_runs": n_runs, "results": []}

    consistent_ct  = sum(1 for r in results if r["is_consistent"])
    overall_avg_std = round(float(np.mean(all_stds)), 4)
    consistent_pct  = round(100.0 * consistent_ct / len(results), 1)

    print(f"\n  Consistency: {consistent_ct}/{len(results)} JDs stable (max_std < 0.10)")
    print(f"  Average max-section std: {overall_avg_std:.4f}")

    return {
        "n_jds":           n_jds,
        "n_runs":          n_runs,
        "threshold_std":   0.10,
        "results":         results,
        "overall_avg_std": overall_avg_std,
        "consistent_pct":  consistent_pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WeightAssignAgent")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Evaluate only first N JDs after offset (default: all)",
    )
    parser.add_argument(
        "--offset", type=int, default=0,
        help="Skip first N JDs (for batched runs, e.g. --offset 20 to skip original 20)",
    )
    parser.add_argument(
        "--ids", type=str, default=None,
        help="Comma-separated JD IDs to evaluate (e.g. jd_003,jd_004). Overrides --limit/--offset.",
    )
    parser.add_argument(
        "--zero-shot", action="store_true",
        help="Disable ChromaDB retrieval — test agent on rubric-only (no few-shots)",
    )
    parser.add_argument(
        "--consistency", action="store_true",
        help="Run consistency test: re-run 4 JDs 3 times each to measure output variance",
    )
    parser.add_argument(
        "--consistency-runs", type=int, default=3,
        help="Number of repetitions per JD in the consistency test (default: 3)",
    )
    parser.add_argument(
        "--consistency-jds", type=int, default=4,
        help="Number of JDs to test in the consistency check (default: 4)",
    )
    args = parser.parse_args()

    print("\n" + "═" * 60)
    print("  WEIGHT ASSIGNMENT AGENT — EVALUATION")
    print("═" * 60)

    # Load test set + few-shot domain map (for quality analysis)
    id_filter = [x.strip() for x in args.ids.split(",")] if args.ids else None
    records   = load_test_set(limit=args.limit, offset=args.offset, ids=id_filter)
    fewshot_domain_map = load_fewshot_domain_map()
    zero_shot          = args.zero_shot

    print(f"\n  Test set       : {len(records)} JDs")
    print(f"  Few-shot pool  : {len(fewshot_domain_map)} examples")
    print(f"  Mode           : {'ZERO-SHOT (no retrieval)' if zero_shot else 'FEW-SHOT (ChromaDB retrieval)'}")
    print(f"  Model          : {Config.GROQ_MODEL}")
    print(f"  Threshold      : {Config.RELEVANCE_THRESHOLD}")
    if args.consistency:
        print(f"  Consistency    : {args.consistency_jds} JDs x {args.consistency_runs} runs")
    print()

    agent = WeightAssignAgent()

    predicted:    list[dict[str, float]] = []
    ground_truth: list[dict[str, float]] = []
    run_log:      list[dict]             = []

    total_start  = time.monotonic()
    partial_path = None  # set once we start writing incremental saves

    def _save_partial(suffix: str = "partial") -> None:
        """Write whatever run_log we have so far so progress is not lost."""
        if not run_log:
            return
        EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
        ts         = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_slug = Config.GROQ_MODEL.replace(":", "-").replace("/", "-")
        mode_tag   = "zeroshot" if zero_shot else "fewshot"
        p = EVAL_OUT_DIR / f"weight_eval_partial_{len(run_log)}jd_{model_slug}_{mode_tag}_{ts}_{suffix}.json"
        with open(p, "w", encoding="utf-8") as fh:
            json.dump({"metadata": {"partial": True, "saved_at": ts}, "run_log": run_log}, fh, indent=2)
        print(f"\n  [partial save] {p.name}")

    try:
        for i, rec in enumerate(records, 1):
            jd_id = rec["jd_id"]
            print(f"  [{i:02d}/{len(records)}] {jd_id}  {rec['role_title'][:45]}", end="", flush=True)

            if i > 1:
                time.sleep(GROQ_DELAY)

            try:
                result  = agent.run(rec["jd_text"], retrieval_threshold=0.0 if zero_shot else None)
                pred_w  = result.weights.to_dict()
                gt_w    = rec["weights"]

                predicted.append(pred_w)
                ground_truth.append(gt_w)

                per_section_err = {
                    s: round(pred_w[s] - gt_w[s], 3) for s in SECTIONS
                }

                # Compute few-shot domain match quality for this entry
                few_shot_ids   = result.few_shot_ids or []
                same_domain_ct = sum(
                    1 for fsid in few_shot_ids
                    if fewshot_domain_map.get(fsid) == rec["domain"]
                )

                print(
                    f"  ok  attempts={result.attempts}"
                    f"  conf={result.confidence:.3f}({result.confidence_level})"
                    f"  few_shots={result.few_shots_used}"
                    f"  domain_match={same_domain_ct}/{len(few_shot_ids)}"
                    f"  {result.latency_ms:.0f}ms"
                    + ("  [NORM]" if result.normalized else "")
                )

                run_log.append({
                    "jd_id":                    jd_id,
                    "role_title":               rec["role_title"],
                    "domain":                   rec["domain"],
                    "seniority":                rec["seniority"],
                    "predicted":                pred_w,
                    "ground_truth":             gt_w,
                    "section_errors":           per_section_err,
                    "few_shots_used":           result.few_shots_used,
                    "few_shot_ids":             result.few_shot_ids,
                    "few_shot_same_domain_count": same_domain_ct,
                    "few_shot_match_pct":       round(same_domain_ct / len(few_shot_ids), 4) if few_shot_ids else 0.0,
                    "attempts":                 result.attempts,
                    "confidence":               round(result.confidence, 4),
                    "confidence_level":         result.confidence_level,
                    "normalized":               result.normalized,
                    "latency_ms":               round(result.latency_ms, 1),
                    "status":                   "ok",
                })

            except RuntimeError as exc:
                print(f"  FAILED: {exc}")
                run_log.append({
                    "jd_id":   jd_id,
                    "status":  "failed",
                    "error":   str(exc),
                })

    except Exception as exc:
        print(f"\n  UNEXPECTED ERROR at JD {i}: {exc}")
        _save_partial("crash")
        raise

    elapsed    = time.monotonic() - total_start
    successful = [r for r in run_log if r["status"] == "ok"]
    failed     = [r for r in run_log if r["status"] != "ok"]

    print(f"\n  Completed {len(successful)}/{len(records)} successfully in {elapsed:.1f}s")

    if not predicted:
        print("  No successful predictions — cannot compute metrics.")
        sys.exit(1)

    # ── Metrics ───────────────────────────────────────────────────────────────
    metrics              = compute_metrics(predicted, ground_truth)
    domain_metrics       = compute_domain_metrics(run_log)
    seniority_metrics    = compute_seniority_metrics(run_log)
    fewshot_quality      = compute_fewshot_quality_metrics(run_log, fewshot_domain_map)
    confidence_mae_table = compute_confidence_mae_table(run_log)

    print_metrics_table(metrics, len(predicted))

    # ── Confidence vs MAE table ────────────────────────────────────────────────
    if confidence_mae_table:
        print(f"  {'Confidence':<12}  {'N':>4}  {'Avg Confidence':>15}  {'Avg MAE':>8}")
        print("  " + "-" * 45)
        for level, m in confidence_mae_table.items():
            print(
                f"  {level:<12}  {m['n']:>4}  "
                f"{m['avg_confidence']:>15.4f}  {m['avg_mae']:>8.4f}"
            )
        print()

    # ── Consistency test (optional) ───────────────────────────────────────────
    consistency_result: dict = {}
    if args.consistency:
        consistency_result = run_consistency_test(
            records=records,
            agent=agent,
            n_runs=args.consistency_runs,
            n_jds=args.consistency_jds,
            zero_shot=zero_shot,
        )

    # ── Save results ──────────────────────────────────────────────────────────
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug  = Config.GROQ_MODEL.replace(":", "-").replace("/", "-")
    mode_tag    = "zeroshot" if zero_shot else "fewshot"
    out_path    = EVAL_OUT_DIR / (
        f"weight_eval_{len(successful)}of{len(records)}jd_{model_slug}_{mode_tag}_{timestamp}.json"
    )

    avg_confidence = round(float(np.mean([r["confidence"] for r in successful])), 4) if successful else 0.0
    normalized_ct  = sum(1 for r in successful if r.get("normalized"))

    output = {
        "metadata": {
            "timestamp":        timestamp,
            "model":            Config.GROQ_MODEL,
            "threshold":        Config.RELEVANCE_THRESHOLD,
            "test_set_size":    len(records),
            "successful":       len(successful),
            "failed":           len(failed),
            "avg_confidence":   avg_confidence,
            "normalized_count": normalized_ct,
            "total_elapsed_s":  round(elapsed, 1),
        },
        "metrics":              metrics,
        "domain_metrics":       domain_metrics,
        "seniority_metrics":    seniority_metrics,
        "fewshot_quality":      fewshot_quality,
        "confidence_mae_table": confidence_mae_table,
        "run_log":              run_log,
    }

    if consistency_result:
        output["consistency"] = consistency_result

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    if successful:
        print(f"  Average confidence : {avg_confidence:.4f}")
        if normalized_ct:
            print(f"  Normalized fallback: {normalized_ct}/{len(successful)} JDs")

    print(f"\n  Results saved: {out_path.name}")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
