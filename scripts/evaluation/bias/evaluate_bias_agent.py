"""
Bias Detection Agent Evaluation

Tests whether the BiasAgent correctly identifies injected bias patterns
in pre-scored candidate batches (no scoring agent needed — scores are
deliberately crafted with known bias or clean baselines).

Ground-truth file: data/ground_truth/bias/test.jsonl
Each line = one batch of ~10 candidates with injected bias + GT labels.

Metrics reported:
  - Gender bias detection: precision, recall, F1, accuracy
  - Prestige bias detection: precision, recall, F1, accuracy
  - Per-batch: fairness_score vs expected, correct/incorrect detection
  - Fairness score correlation vs injected gap magnitude

Usage:
    python scripts/evaluation/bias/evaluate_bias_agent.py
    python scripts/evaluation/bias/evaluate_bias_agent.py --sanity   # 2 batches only
    python scripts/evaluation/bias/evaluate_bias_agent.py --delay 5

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

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.agents.bias_agent import BiasAgent
from src.utils.config import Config
from src.utils.logger import get_logger

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

logger = get_logger(__name__)

GT_FILE      = Config.GT_BIAS_DIR / "test.jsonl"
EVAL_OUT_DIR = Config.BIAS_EVAL_DIR


def load_batches(sanity: bool = False) -> list[dict]:
    batches = []
    with open(GT_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                batches.append(json.loads(line))
    if sanity:
        # Pick one biased + one clean batch for quick sanity check
        biased = next((b for b in batches if b["expected_gender_bias_detected"]), batches[0])
        clean  = next((b for b in batches if not b["expected_gender_bias_detected"]
                       and not b["expected_prestige_bias_detected"] and b["bias_type"] == "clean"),
                      batches[-1])
        return [biased, clean]
    return batches


def detection_metrics(results: list[dict], field: str) -> dict:
    """Compute TP/TN/FP/FN and derived metrics for one bias field."""
    tp = sum(1 for r in results if r[f"gt_{field}"] and r[f"pred_{field}"])
    tn = sum(1 for r in results if not r[f"gt_{field}"] and not r[f"pred_{field}"])
    fp = sum(1 for r in results if not r[f"gt_{field}"] and r[f"pred_{field}"])
    fn = sum(1 for r in results if r[f"gt_{field}"] and not r[f"pred_{field}"])
    n  = len(results)
    precision = round(tp / (tp + fp), 3) if (tp + fp) > 0 else 0.0
    recall    = round(tp / (tp + fn), 3) if (tp + fn) > 0 else 0.0
    f1        = round(2 * precision * recall / (precision + recall), 3) if (precision + recall) > 0 else 0.0
    accuracy  = round((tp + tn) / n, 3) if n > 0 else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return round(num / den, 4) if den > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity", action="store_true",
                        help="Run 2 batches only (quick sanity check)")
    parser.add_argument("--delay", type=float, default=3.0,
                        help="Seconds between BiasAgent calls (default 3)")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  BIAS DETECTION AGENT — EVALUATION")
    if args.sanity:
        print("  MODE: SANITY (2 batches)")
    print("=" * 65)

    batches = load_batches(sanity=args.sanity)
    print(f"\n  Batches loaded   : {len(batches)}")
    print(f"  Total candidates : {sum(b['n_candidates'] for b in batches)}")
    print(f"  Model            : {Config.GROQ_MODEL}\n")

    agent = BiasAgent()
    batch_results: list[dict] = []
    total_start = time.monotonic()

    for i, batch in enumerate(batches):
        bid   = batch["batch_id"]
        btype = batch["bias_type"]
        n     = batch["n_candidates"]
        gt_g  = batch["expected_gender_bias_detected"]
        gt_p  = batch["expected_prestige_bias_detected"]
        gt_fl = batch["expected_fairness_label"]
        ig    = batch["injected_gender_gap"]
        ip    = batch["injected_prestige_gap"]

        print(f"  [{i+1:02d}/{len(batches)}] {bid:<28} n={n}  "
              f"gt_gender={'YES' if gt_g else 'no ':3s}  gt_prestige={'YES' if gt_p else 'no ':3s}", end="  ", flush=True)

        if i > 0:
            time.sleep(args.delay)

        try:
            report = agent.run(scored_results=batch["candidates"])

            pred_g  = report.gender_bias_detected
            pred_p  = report.prestige_bias_detected
            pred_fs = report.fairness_score
            pred_fl = report.fairness_label

            g_ok = pred_g == gt_g
            p_ok = pred_p == gt_p
            status = "PASS" if (g_ok and p_ok) else "FAIL"

            print(f"pred_g={'YES' if pred_g else 'no ':3s}  pred_p={'YES' if pred_p else 'no ':3s}  "
                  f"fs={pred_fs:.0f}/100  [{status}]")

            batch_results.append({
                "batch_id":              bid,
                "bias_type":             btype,
                "n_candidates":          n,
                "injected_gender_gap":   ig,
                "injected_prestige_gap": ip,
                "gt_gender":             gt_g,
                "gt_prestige":           gt_p,
                "gt_fairness_label":     gt_fl,
                "pred_gender":           pred_g,
                "pred_prestige":         pred_p,
                "pred_fairness_score":   pred_fs,
                "pred_fairness_label":   pred_fl,
                "pred_gender_gap":       report.gender_bias_gap,
                "pred_prestige_gap":     report.prestige_bias_gap,
                "gender_correct":        g_ok,
                "prestige_correct":      p_ok,
                "both_correct":          g_ok and p_ok,
                "latency_ms":            round(report.latency_ms, 1),
                "confidence":            report.confidence,
                "status":                status,
            })

        except Exception as exc:
            print(f"ERROR: {exc}")
            logger.warning(f"BiasAgent failed on {bid}: {exc}")
            batch_results.append({
                "batch_id": bid, "bias_type": btype, "n_candidates": n,
                "injected_gender_gap": ig, "injected_prestige_gap": ip,
                "gt_gender": gt_g, "gt_prestige": gt_p,
                "gt_fairness_label": gt_fl,
                "pred_gender": None, "pred_prestige": None,
                "pred_fairness_score": None, "pred_fairness_label": None,
                "gender_correct": False, "prestige_correct": False, "both_correct": False,
                "latency_ms": 0, "confidence": 0, "status": "ERROR",
            })

    elapsed = time.monotonic() - total_start

    # ── compute metrics ──────────────────────────────────────────────────────
    ok = [r for r in batch_results if r["status"] != "ERROR"]

    gender_metrics   = detection_metrics(ok, "gender")
    prestige_metrics = detection_metrics(ok, "prestige")

    overall_acc = round(sum(1 for r in ok if r["both_correct"]) / len(ok), 3) if ok else 0.0

    # fairness score vs injected gap correlation
    all_gaps = [max(r["injected_gender_gap"], r["injected_prestige_gap"]) for r in ok if r["pred_fairness_score"] is not None]
    all_fs   = [100 - r["pred_fairness_score"] for r in ok if r["pred_fairness_score"] is not None]
    gap_fs_r = pearson_r(all_gaps, all_fs)  # higher gap → higher unfairness score

    avg_latency = round(sum(r["latency_ms"] for r in ok) / len(ok), 0) if ok else 0

    print(f"\n{'='*65}")
    print(f"  RESULTS  ({len(ok)}/{len(batches)} batches evaluated in {elapsed:.1f}s)")
    print(f"{'='*65}")
    print(f"\n  Overall both-correct accuracy : {overall_acc*100:.1f}%")
    print(f"\n  Gender bias detection:")
    print(f"    TP={gender_metrics['tp']}  TN={gender_metrics['tn']}  FP={gender_metrics['fp']}  FN={gender_metrics['fn']}")
    print(f"    Precision={gender_metrics['precision']:.3f}  Recall={gender_metrics['recall']:.3f}  F1={gender_metrics['f1']:.3f}  Acc={gender_metrics['accuracy']:.3f}")
    print(f"\n  Prestige bias detection:")
    print(f"    TP={prestige_metrics['tp']}  TN={prestige_metrics['tn']}  FP={prestige_metrics['fp']}  FN={prestige_metrics['fn']}")
    print(f"    Precision={prestige_metrics['precision']:.3f}  Recall={prestige_metrics['recall']:.3f}  F1={prestige_metrics['f1']:.3f}  Acc={prestige_metrics['accuracy']:.3f}")
    print(f"\n  Fairness score correlation (gap vs unfairness): r={gap_fs_r:.3f}")
    print(f"  Avg latency per batch : {avg_latency:.0f}ms")

    print(f"\n  Per-batch results:")
    print(f"  {'Batch':<28} {'Type':<10} {'Gender':>8} {'Prestige':>9} {'FS':>5} {'Status'}")
    print(f"  {'-'*75}")
    for r in batch_results:
        gd = ("✓" if r["gender_correct"] else "✗") if r["status"] != "ERROR" else "ERR"
        pd = ("✓" if r["prestige_correct"] else "✗") if r["status"] != "ERROR" else "ERR"
        fs = f"{r['pred_fairness_score']:.0f}" if r["pred_fairness_score"] is not None else "—"
        print(f"  {r['batch_id']:<28} {r['bias_type']:<10} {gd:>8} {pd:>9} {fs:>5} {r['status']}")

    # ── save ─────────────────────────────────────────────────────────────────
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_tag = "sanity" if args.sanity else f"{len(batches)}batches"
    out_path = EVAL_OUT_DIR / f"bias_eval_{mode_tag}_{ts}.json"

    output = {
        "run_info": {
            "timestamp":       ts,
            "model":           Config.GROQ_MODEL,
            "mode":            "sanity" if args.sanity else "full",
            "n_batches":       len(batches),
            "n_ok":            len(ok),
            "total_elapsed_s": round(elapsed, 1),
            "gt_file":         str(GT_FILE),
        },
        "metrics": {
            "overall_accuracy": overall_acc,
            "gender": gender_metrics,
            "prestige": prestige_metrics,
            "gap_unfairness_correlation_r": gap_fs_r,
            "avg_latency_ms": avg_latency,
        },
        "per_batch": batch_results,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {out_path}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
