"""
Pipeline Evaluation — Text Candidates (cal_*)

Candidates with the same jd_role are sent as ONE batch call so bias detection
fires automatically (same JD, same seniority → meaningful fairness check).
Single-candidate roles fall back to individual mode.

Flow per role group:
  resume_text → temp .txt → parallel_extract_node (ResumeExtractorAgent)
              → parallel_weight_node  (WeightAssignAgent, cached)
              → scoring_node          (batch → ResumeScoringAgent + BiasAgent)

JD text loaded from data/ground_truth/scoring/jd_texts/<role_slug>.txt

Results saved to evaluations/pipeline/results/pipeline_eval_text_<timestamp>.json

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.graph.main_graph import run_graph
from src.agents.weight_assign_agent import WeightAssignAgent
from src.graph.nodes.parallel_extract_node import _extract_from_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

SCORING_GT  = Path(__file__).parent / "gt_text_candidates.jsonl"  # cal_*
SCORING_IN  = ROOT / "data" / "ground_truth" / "scoring" / "input.jsonl"
JD_DIR      = ROOT / "data" / "ground_truth" / "scoring" / "jd_texts"
OUT_DIR     = ROOT / "evaluations" / "pipeline" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVAL_USER_ID   = 6
EVAL_USER_NAME = "Nadia Hussain"
EVAL_USER_ROLE = "HR"


def jd_slug(role: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", role.lower()).strip("_")[:60]


def load_jd_text(role: str) -> str:
    path = JD_DIR / f"{jd_slug(role)}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return f"Job title: {role}"


def write_temp_txt(candidate_name: str, resume_text: str) -> str:
    prefix = "eval_" + re.sub(r"[^a-z0-9]", "_", candidate_name.lower())[:15] + "_"
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8", prefix=prefix,
    )
    tmp.write(resume_text); tmp.flush(); tmp.close()
    return tmp.name


def _avg(vals: list) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return round(num / den, 4) if den > 0 else 0.0


def extract_scored(agent_out: dict, name: str) -> dict:
    """Pull the scored dict for a candidate from single or batch agent output."""
    if agent_out.get("action") == "batch_scored":
        for r in (agent_out.get("results") or []):
            if r.get("candidate_name", "").lower() == name.lower():
                return r
        name_lower = name.lower().split()[0]
        for r in (agent_out.get("results") or []):
            if name_lower in r.get("candidate_name", "").lower():
                return r
        return {}
    return agent_out.get("result") or {}


def main():
    gt_map    = {r["id"]: r for r in (json.loads(l) for l in open(SCORING_GT, encoding="utf-8") if l.strip())}
    input_map = {r["id"]: r for r in (json.loads(l) for l in open(SCORING_IN,  encoding="utf-8") if l.strip())}

    cal_pairs: list[tuple[dict, dict]] = []
    for pid, gt in gt_map.items():
        if pid in input_map:
            cal_pairs.append((gt, input_map[pid]))
        else:
            print(f"  WARNING: {pid} not found in input.jsonl — skipping")

    print(f"\n{'='*70}")
    print(f"  PIPELINE EVAL — Text candidates ({len(cal_pairs)} cal_* pairs, batched by role)")
    print(f"{'='*70}")

    wa = WeightAssignAgent()
    results: list[dict] = []
    bias_reports: list[dict] = []
    total_start = time.monotonic()
    all_temp_files: list[str] = []

    # Group by jd_role — each group becomes one batch call
    batches: dict[str, list] = defaultdict(list)
    for gt, inp in cal_pairs:
        batches[gt["jd_role"]].append((gt, inp))

    for batch_role, batch in batches.items():
        jd_text = load_jd_text(batch_role)
        n = len(batch)
        print(f"\n  ROLE: {batch_role} ({n} candidate(s)) — {'BATCH' if n > 1 else 'SINGLE'} mode")

        # Weights once per role
        cached_weights: dict = {}
        try:
            wr = wa.run(jd_text)
            w  = wr.weights
            cached_weights = {
                "basic_info": w.basic_info, "skills": w.skills,
                "experience": w.experience, "education": w.education,
                "self_evaluation": w.self_evaluation,
            }
            print(f"  Weights: sk={w.skills} ex={w.experience} ed={w.education} "
                  f"bi={w.basic_info} se={w.self_evaluation}")
        except Exception as e:
            print(f"  Weight agent failed: {e}")

        # Build pre_extracted + uploaded_files + temp file paths for the whole role group
        pre_extracted_all: list[dict] = []
        uploaded_all: list[str] = []
        gt_by_name: dict[str, dict] = {}
        role_temp_files: list[str] = []

        for gt, inp in batch:
            resume_text = inp.get("resume_text", "") or f"Name: {gt['candidate_name']}\n"
            txt_path    = write_temp_txt(gt["candidate_name"], resume_text)
            role_temp_files.append(txt_path)
            all_temp_files.append(txt_path)

            raw_text = _extract_from_path(txt_path)
            pre_extracted_all.append({
                "name":      gt["candidate_name"],
                "text":      raw_text,
                "file_path": txt_path,
            })
            uploaded_all.append(txt_path)
            gt_by_name[gt["candidate_name"]] = gt
            print(f"    [{gt['id']}] {gt['candidate_name']}  ({len(resume_text)} chars)")

        t0 = time.monotonic()
        try:
            _, state = run_graph(
                message           = f"Score these candidates for {batch_role}.",
                user_id           = EVAL_USER_ID,
                user_name         = EVAL_USER_NAME,
                user_role         = EVAL_USER_ROLE,
                slots             = {"jd_text": jd_text, "role_title": batch_role, "resume_input_type": "single PDF", "jd_input_type": "text"},
                history           = [],
                uploaded_files    = uploaded_all,
                jd_weights        = cached_weights or None,
                extracted_resumes = pre_extracted_all,
            )
            latency = time.monotonic() - t0
            agent_out = (state.get("agent_output") or {})
            bias_dict = state.get("bias_report")

            if bias_dict:
                bias_dict["jd_role"] = batch_role
                bias_reports.append(bias_dict)
                print(f"  Bias: fairness={bias_dict.get('fairness_score','?')} "
                      f"label={bias_dict.get('fairness_label','?')}")

            for gt, inp in batch:
                name     = gt["candidate_name"]
                pid      = gt["id"]
                scored   = extract_scored(agent_out, name)
                pred     = scored.get("overall", 0.0)
                gt_score = gt.get("overall", 0.0)
                delta    = abs(pred - gt_score)
                status   = "OK" if pred > 0 else "CRASH"
                print(f"    [{pid}] GT={gt_score}  Pred={pred:.2f}  Δ={delta:.2f}  [{status}]")

                results.append({
                    "pair_id":      pid,
                    "candidate":    name,
                    "jd_role":      batch_role,
                    "source":       "text",
                    "run_mode":     "batch" if n > 1 else "single",
                    "gt_overall":   gt_score,
                    "pred_overall": pred,
                    "delta":        round(delta, 4),
                    "pred_fit":     scored.get("fit_level", ""),
                    "gt_fit":       gt.get("fit_level", ""),
                    "pred_scores":  scored.get("section_scores", {}),
                    "pred_weights": scored.get("weights", {}),
                    "status":       status,
                    "latency_s":    round(latency / n, 2),
                })

        except Exception as e:
            latency = time.monotonic() - t0
            print(f"  ERROR: {e}")
            for gt, inp in batch:
                results.append({
                    "pair_id": gt["id"], "candidate": gt["candidate_name"],
                    "jd_role": batch_role, "source": "text",
                    "run_mode": "batch" if n > 1 else "single",
                    "gt_overall": gt.get("overall", 0.0), "pred_overall": 0.0,
                    "delta": gt.get("overall", 0.0), "status": f"ERROR: {e}",
                    "latency_s": round(latency / n, 2),
                })

    # Cleanup temp files
    for f in all_temp_files:
        try:
            os.unlink(f)
        except OSError:
            pass

    elapsed = time.monotonic() - total_start
    ok      = [r for r in results if r.get("status") == "OK"]
    deltas  = [r["delta"] for r in ok]
    preds   = [r["pred_overall"] for r in ok]
    gts     = [r["gt_overall"]   for r in ok]

    fit_ok  = [r for r in ok if r.get("pred_fit") and r.get("gt_fit")]
    fit_acc = round(sum(r["pred_fit"] == r["gt_fit"] for r in fit_ok) / len(fit_ok), 4) if fit_ok else 0.0

    metrics = {
        "n_total":        len(results),
        "n_ok":           len(ok),
        "n_crash":        len(results) - len(ok),
        "mae":            _avg(deltas),
        "pearson_r":      _pearson(preds, gts),
        "fit_accuracy":   fit_acc,
        "n_bias_reports": len(bias_reports),
        "elapsed_s":      round(elapsed, 1),
    }

    print(f"\n{'='*70}")
    print(f"  TEXT EVAL COMPLETE — {len(ok)}/{len(results)} scored")
    print(f"  MAE={metrics['mae']:.4f}  Pearson r={metrics['pearson_r']:.4f}  "
          f"Fit acc={fit_acc:.2%}  Bias reports={len(bias_reports)}")
    print(f"  Elapsed: {elapsed/60:.1f} min")
    print(f"{'='*70}")

    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUT_DIR / f"pipeline_eval_text_{ts}.json"
    out.write_text(json.dumps({
        "metrics":      metrics,
        "results":      results,
        "bias_reports": bias_reports,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  Results saved → {out}")


if __name__ == "__main__":
    main()
