"""
Merge two weight agent evaluation result JSONs into one combined result.

Usage:
    python scripts/evaluation/weight_assignment/merge_results.py \
        --a evaluations/weight_assignment/results/weight_eval_30of30jd_...json \
        --b evaluations/weight_assignment/results/weight_eval_20of20jd_...json \
        --out evaluations/weight_assignment/results/weight_eval_50of50jd_combined.json

Author: Hassam Kafeel
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

BASE_DIR = Path(__file__).resolve().parents[3]
EVAL_DIR = BASE_DIR / "evaluations" / "weight_assignment" / "results"
SECTIONS = ["basic_info", "skills", "experience", "education", "self_evaluation"]


def recompute_metrics(run_log: list[dict]) -> dict:
    """Recompute all metrics from the merged run_log."""
    predicted = [r["predicted"] for r in run_log]
    gt        = [r["ground_truth"] for r in run_log]

    metrics = {}
    for s in SECTIONS:
        pv = np.array([p[s] for p in predicted])
        gv = np.array([g[s] for g in gt])
        errors = pv - gv
        mae = float(np.mean(np.abs(errors)))
        me  = float(np.mean(errors))
        r, _ = pearsonr(pv, gv) if len(pv) > 2 else (float("nan"), None)
        metrics[s] = {"mae": round(mae,4), "me": round(me,4), "pearson_r": round(r,4) if r==r else None}

    all_p = np.concatenate([[p[s] for s in SECTIONS] for p in predicted])
    all_g = np.concatenate([[g[s] for s in SECTIONS] for g in gt])
    err   = all_p - all_g
    r_all, _ = pearsonr(all_p, all_g)
    metrics["overall"] = {
        "mae":       round(float(np.mean(np.abs(err))), 4),
        "me":        round(float(np.mean(err)), 4),
        "pearson_r": round(float(r_all), 4),
    }
    return metrics


def recompute_domain_metrics(run_log: list[dict]) -> dict:
    domain_map: dict[str, list] = {}
    for r in run_log:
        domain_map.setdefault(r["domain"], []).append(r)
    out = {}
    for domain, rows in domain_map.items():
        predicted = [r["predicted"] for r in rows]
        gt        = [r["ground_truth"] for r in rows]
        out[domain] = {"n": len(rows), "metrics": recompute_metrics_lists(predicted, gt)}
    return out


def recompute_seniority_metrics(run_log: list[dict]) -> dict:
    sen_map: dict[str, list] = {}
    for r in run_log:
        sen_map.setdefault(r["seniority"], []).append(r)
    out = {}
    for sen, rows in sen_map.items():
        predicted = [r["predicted"] for r in rows]
        gt        = [r["ground_truth"] for r in rows]
        out[sen] = {"n": len(rows), "metrics": recompute_metrics_lists(predicted, gt)}
    return out


def recompute_metrics_lists(predicted: list[dict], gt: list[dict]) -> dict:
    if not predicted:
        return {}
    metrics = {}
    for s in SECTIONS:
        pv = np.array([p[s] for p in predicted])
        gv = np.array([g[s] for g in gt])
        errors = pv - gv
        mae = float(np.mean(np.abs(errors)))
        me  = float(np.mean(errors))
        r, _ = pearsonr(pv, gv) if len(pv) > 2 else (float("nan"), None)
        r_val = round(float(r), 4) if r == r else None
        metrics[s] = {"mae": round(mae,4), "me": round(me,4), "pearson_r": r_val}
    all_p = np.concatenate([[p[s] for s in SECTIONS] for p in predicted])
    all_g = np.concatenate([[g[s] for s in SECTIONS] for g in gt])
    err   = all_p - all_g
    r_all, _ = pearsonr(all_p, all_g) if len(all_p) > 2 else (float("nan"), None)
    metrics["overall"] = {
        "mae":       round(float(np.mean(np.abs(err))), 4),
        "me":        round(float(np.mean(err)), 4),
        "pearson_r": round(float(r_all), 4) if r_all == r_all else None,
    }
    return metrics


def find_latest(pattern: str) -> Path | None:
    files = sorted(EVAL_DIR.glob(pattern), reverse=True)
    return files[0] if files else None


def _load_consistency_for_report() -> dict | None:
    """
    Load the latest consistency JSON and transform it into the flat dict
    that fig6_consistency() and Section 5 of the report expect:
      consistent_count, consistent_pct, n_jds, n_runs, threshold_std,
      overall_avg_std, overall_pairwise_mae,
      per_section_avg_std, per_section_max_std, per_section_avg_pairwise_mae,
      results (list — each has jd_id, max_spread, is_consistent, std_per_section, mae_per_section)
    """
    files = sorted(EVAL_DIR.glob("consistency_*.json"), reverse=True)
    if not files:
        return None
    raw = json.load(open(files[0], encoding="utf-8"))
    agg  = raw.get("aggregate", {})
    meta = raw.get("metadata", {})
    return {
        "source_file":             files[0].name,
        "consistent_count":        agg.get("consistent_count", 0),
        "consistent_pct":          agg.get("consistent_pct", 0.0),
        "n_jds":                   meta.get("n_jds", 0),
        "n_runs":                  meta.get("n_runs", 3),
        "threshold_std":           meta.get("consistency_threshold", 0.10),
        "overall_avg_std":         agg.get("avg_max_spread", 0.0),
        "overall_pairwise_mae":    agg.get("overall_pairwise_mae", 0.0),
        "per_section_avg_std":     agg.get("per_section_avg_std", {}),
        "per_section_max_std":     agg.get("per_section_max_std", {}),
        "per_section_avg_pairwise_mae": agg.get("per_section_avg_pairwise_mae", {}),
        "results":                 [
            r for r in raw.get("results", []) if r.get("status") == "ok"
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a",   type=Path, default=None, help="First result JSON (30 JDs)")
    parser.add_argument("--b",   type=Path, default=None, help="Second result JSON (20 JDs)")
    parser.add_argument("--out", type=Path, default=None, help="Output path for merged result")
    args = parser.parse_args()

    # Auto-discover if not given
    path_a = args.a or find_latest("weight_eval_30of30jd_*.json")
    path_b = args.b or find_latest("weight_eval_20of20jd_*.json")
    if not path_a or not path_a.exists():
        print(f"ERROR: could not find 30-JD result. Pass --a path/to/file.json"); sys.exit(1)
    if not path_b or not path_b.exists():
        print(f"ERROR: could not find 20-JD result. Pass --b path/to/file.json"); sys.exit(1)

    print(f"Loading A: {path_a.name}")
    print(f"Loading B: {path_b.name}")

    da = json.load(open(path_a, encoding="utf-8"))
    db = json.load(open(path_b, encoding="utf-8"))

    # Merge run_logs (deduplicate by jd_id — A takes priority)
    a_log = da.get("run_log", [])
    b_log = db.get("run_log", [])
    a_ids = {r["jd_id"] for r in a_log}
    merged_log = a_log + [r for r in b_log if r["jd_id"] not in a_ids]
    merged_log.sort(key=lambda r: r["jd_id"])

    n = len(merged_log)
    print(f"Merged run_log: {len(a_log)} + {len(b_log)} -> {n} unique JDs")

    # Recompute all metrics
    metrics          = recompute_metrics(merged_log)
    domain_metrics   = recompute_domain_metrics(merged_log)
    seniority_metrics = recompute_seniority_metrics(merged_log)

    # Merge metadata
    avg_conf = round(sum(r.get("confidence", 0) for r in merged_log) / n, 4)
    total_elapsed = round(
        da["metadata"].get("total_elapsed_s", 0) + db["metadata"].get("total_elapsed_s", 0), 1
    )
    # Auto-embed latest consistency JSON (transforms into report-ready format)
    consistency_embed = _load_consistency_for_report()
    if consistency_embed:
        print(f"Consistency  : {consistency_embed['consistent_pct']:.1f}% reproducibility"
              f" ({consistency_embed['consistent_count']}/{consistency_embed['n_jds']} JDs,"
              f" {consistency_embed['n_runs']} runs)")
    else:
        print("Consistency  : no consistency JSON found — run evaluate_consistency.py first")

    merged = {
        "metadata": {
            "timestamp":       datetime.now().strftime("%Y%m%d_%H%M%S"),
            "model":           da["metadata"].get("model", ""),
            "threshold":       da["metadata"].get("threshold", 1.1),
            "test_set_size":   n,
            "successful":      n,
            "failed":          0,
            "avg_confidence":  avg_conf,
            "normalized_count": da["metadata"].get("normalized_count", 0) + db["metadata"].get("normalized_count", 0),
            "total_elapsed_s": total_elapsed,
            "source_files":    [path_a.name, path_b.name],
        },
        "metrics":           metrics,
        "domain_metrics":    domain_metrics,
        "seniority_metrics": seniority_metrics,
        "fewshot_quality":   da.get("fewshot_quality", {}),
        "confidence_mae_table": da.get("confidence_mae_table", {}),
        "run_log":           merged_log,
        "consistency":       consistency_embed or {},
    }

    out_path = args.out or (EVAL_DIR / f"weight_eval_{n}of{n}jd_combined_{merged['metadata']['timestamp']}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print(f"\nMerged result saved: {out_path.name}")
    print(f"Overall MAE : {metrics['overall']['mae']}")
    print(f"Pearson r   : {metrics['overall']['pearson_r']}")


if __name__ == "__main__":
    main()
