"""
Pipeline Evaluation — PDF Candidates (real_* and cross_*)

Candidates with the same jd_role are sent as ONE batch call so bias detection
fires automatically (same JD, same seniority → meaningful fairness check).
Single-candidate roles fall back to individual mode.

Flow per role group:
  PDFs → parallel_extract_node (ResumeExtractorAgent, parallel)
        → parallel_weight_node  (WeightAssignAgent, cached)
        → scoring_node          (batch → ResumeScoringAgent + BiasAgent)

JD text loaded from data/ground_truth/scoring/jd_texts/<role_slug>.txt

Results saved to evaluations/pipeline/results/pipeline_eval_pdf_<timestamp>.json

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""
from __future__ import annotations

import json
import csv
import re
import sys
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

SCORING_GT  = Path(__file__).parent / "gt_pdf_candidates.jsonl"   # real_* + cross_*
PDF_MAP_CSV = ROOT / "data" / "ground_truth" / "scoring" / "pdf_candidate_mapping_template.csv"
SCORING_IN  = ROOT / "data" / "ground_truth" / "scoring" / "input.jsonl"
JD_DIR      = ROOT / "data" / "ground_truth" / "scoring" / "jd_texts"
RESUME_DIR  = ROOT / "data" / "datasets" / "resumes"
OUT_DIR     = ROOT / "evaluations" / "pipeline" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVAL_USER_ID   = 6
EVAL_USER_NAME = "Nadia Hussain"
EVAL_USER_ROLE = "HR"


def build_pdf_map() -> dict[str, Path]:
    m: dict[str, Path] = {}
    for p in RESUME_DIR.rglob("*.pdf"):
        stem = re.sub(r"_\d{10,}$", "", p.stem).replace("_", " ").lower().strip()
        m[stem] = p
    return m


def load_manual_pdf_map() -> dict[str, Path]:
    """Load deterministic pair_id -> PDF path mapping from manual CSV."""
    mapping: dict[str, Path] = {}
    if not PDF_MAP_CSV.exists():
        return mapping
    with PDF_MAP_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pair_id = (row.get("pair_id") or "").strip()
            raw_path = (row.get("manual_pdf_path") or "").strip().strip('"')
            if not pair_id or not raw_path:
                continue
            p = Path(raw_path)
            if p.exists():
                mapping[pair_id] = p
    return mapping


def find_pdf(pdf_map: dict[str, Path], candidate_name: str) -> Path | None:
    name = re.sub(r"[^a-z ]", "", candidate_name.lower()).strip()
    if name in pdf_map:
        return pdf_map[name]
    parts = name.split()
    return next((v for k, v in pdf_map.items() if parts and all(t in k for t in parts[:2])), None)


def jd_slug(role: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", role.lower()).strip("_")[:60]


def load_jd_text(role: str) -> str:
    path = JD_DIR / f"{jd_slug(role)}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return f"Job title: {role}"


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
        # fuzzy fallback — first token match
        name_lower = name.lower().split()[0]
        for r in (agent_out.get("results") or []):
            if name_lower in r.get("candidate_name", "").lower():
                return r
        return {}
    return agent_out.get("result") or {}


def main():
    gt_map    = {r["id"]: r for r in (json.loads(l) for l in open(SCORING_GT, encoding="utf-8") if l.strip())}
    pdf_map   = build_pdf_map()
    manual_map = load_manual_pdf_map()

    # Resolve PDFs for every GT pair
    pdf_pairs: list[tuple[dict, Path]] = []
    for gt in gt_map.values():
        pdf = manual_map.get(gt["id"]) or find_pdf(pdf_map, gt["candidate_name"])
        if pdf:
            pdf_pairs.append((gt, pdf))
        else:
            print(f"  WARNING: no PDF found for {gt['id']} — {gt['candidate_name']}")

    print(f"\n{'='*70}")
    print(f"  PIPELINE EVAL — PDF candidates ({len(pdf_pairs)} pairs, batched by role)")
    print(f"{'='*70}")

    wa = WeightAssignAgent()
    results: list[dict] = []
    bias_reports: list[dict] = []
    total_start = time.monotonic()

    # Group by jd_role — each group becomes one batch call
    batches: dict[str, list] = defaultdict(list)
    for gt, pdf in pdf_pairs:
        batches[gt["jd_role"]].append((gt, pdf))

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

        # Build pre_extracted + uploaded_files for the whole role group
        pre_extracted_all: list[dict] = []
        uploaded_all: list[str] = []
        gt_by_name: dict[str, dict] = {}

        for gt, pdf_path in batch:
            raw_text = _extract_from_path(str(pdf_path))
            pre_extracted_all.append({
                "name": gt["candidate_name"],
                "text": raw_text,
                "file_path": str(pdf_path),
            })
            uploaded_all.append(str(pdf_path))
            gt_by_name[gt["candidate_name"]] = gt
            print(f"    [{gt['id']}] {gt['candidate_name']}  ({len(raw_text)} chars)")

        t0 = time.monotonic()
        try:
            _, state = run_graph(
                message           = f"Score these candidates for {batch_role}.",
                user_id           = EVAL_USER_ID,
                user_name         = EVAL_USER_NAME,
                user_role         = EVAL_USER_ROLE,
                slots             = {"jd_text": jd_text, "role_title": batch_role, "resume_input_type": "multiple PDFs", "jd_input_type": "text"},
                history           = [],
                uploaded_files    = uploaded_all,
                jd_weights        = cached_weights or None,
                extracted_resumes = pre_extracted_all,
            )
            latency = time.monotonic() - t0
            agent_out  = (state.get("agent_output") or {})
            bias_dict  = state.get("bias_report")

            if bias_dict:
                bias_dict["jd_role"] = batch_role
                bias_reports.append(bias_dict)
                print(f"  Bias: fairness={bias_dict.get('fairness_score','?')} "
                      f"label={bias_dict.get('fairness_label','?')}")

            for gt, pdf_path in batch:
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
                    "file":         pdf_path.name,
                    "source":       "pdf",
                    "run_mode":     "batch" if n > 1 else "single",
                    "gt_overall":   gt_score,
                    "pred_overall": pred,
                    "delta":        round(delta, 4),
                    "pred_fit":     scored.get("fit_level", ""),
                    "gt_fit":       gt.get("fit_level", ""),
                    "pred_scores":  scored.get("section_scores", {}),
                    "pred_weights": scored.get("weights", {}),
                    "status":       status,
                    "latency_s":    round(latency / n, 2),  # per-candidate share
                })

        except Exception as e:
            latency = time.monotonic() - t0
            print(f"  ERROR: {e}")
            for gt, pdf_path in batch:
                results.append({
                    "pair_id": gt["id"], "candidate": gt["candidate_name"],
                    "jd_role": batch_role, "file": pdf_path.name, "source": "pdf",
                    "run_mode": "batch" if n > 1 else "single",
                    "gt_overall": gt.get("overall", 0.0), "pred_overall": 0.0,
                    "delta": gt.get("overall", 0.0), "status": f"ERROR: {e}",
                    "latency_s": round(latency / n, 2),
                })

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
    print(f"  PDF EVAL COMPLETE — {len(ok)}/{len(results)} scored")
    print(f"  MAE={metrics['mae']:.4f}  Pearson r={metrics['pearson_r']:.4f}  "
          f"Fit acc={fit_acc:.2%}  Bias reports={len(bias_reports)}")
    print(f"  Elapsed: {elapsed/60:.1f} min")
    print(f"{'='*70}")

    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUT_DIR / f"pipeline_eval_pdf_{ts}.json"
    out.write_text(json.dumps({
        "metrics":      metrics,
        "results":      results,
        "bias_reports": bias_reports,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  Results saved → {out}")


if __name__ == "__main__":
    main()
