"""
System Evaluation (72 Pairs) vs Standalone Agents.

Runs the full LangGraph pipeline on the curated 72 JD+PDF pairs and compares
results against standalone references:
  - Weight GT (source of truth): evaluations/system/ground_truth/weight_gt_source_test.jsonl
  - Scoring GT: data/ground_truth/scoring/test_107_with_scores.jsonl
  - Extraction GT (50 resumes): evaluations/system/ground_truth/resume_extraction_gt_source_50.jsonl

Extra robustness checks included:
  - weight few-shot retrieval count
  - scoring retrieved examples count
  - explain called / non-empty / appended to scoring response
  - interleaved negative checks (wrong user / wrong intent), only in sanity mode

Usage:
  python scripts/evaluation/pipeline/evaluate_system_72pairs_vs_standalone.py --sanity
  python scripts/evaluation/pipeline/evaluate_system_72pairs_vs_standalone.py --delay 4
  python scripts/evaluation/pipeline/evaluate_system_72pairs_vs_standalone.py --start 18 --limit 17 --delay 4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.graph.main_graph import run_graph
from src.agents.weight_assign_agent import WeightAssignAgent
from src.utils.logger import get_logger

logger = get_logger(__name__)

INPUT_72 = ROOT / "evaluations" / "system" / "inputs" / "pipeline_input_72_pdf_pairs.json"
WEIGHT_GT = ROOT / "evaluations" / "system" / "ground_truth" / "weight_gt_source_test.jsonl"
EXTRACT_GT = ROOT / "evaluations" / "system" / "ground_truth" / "resume_extraction_gt_source_50.jsonl"
SCORING_GT = ROOT / "data" / "ground_truth" / "scoring" / "test_107_with_scores.jsonl"
SCORING_SA = ROOT / "evaluations" / "scoring" / "results" / "scoring_eval_107_final_few_shot.json"
LINK_IDS = ROOT / "evaluations" / "system" / "linking" / "system_72_link_ids.json"

SANITY_DIR = ROOT / "evaluations" / "system" / "sanity"
RESULT_DIR = ROOT / "evaluations" / "system" / "results"

EVAL_USER = {"id": 6, "name": "Nadia Hussain", "role": "HR"}
WRONG_USER = {"id": 8, "name": "Zara Khan", "role": "Finance"}


def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _safe_float(v, default=0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _section_keys() -> list[str]:
    return ["basic_info", "skills", "experience", "education", "self_evaluation"]


def _as_weights_dict(w_obj) -> dict:
    return {
        "basic_info": _safe_float(getattr(w_obj, "basic_info", 0)),
        "skills": _safe_float(getattr(w_obj, "skills", 0)),
        "experience": _safe_float(getattr(w_obj, "experience", 0)),
        "education": _safe_float(getattr(w_obj, "education", 0)),
        "self_evaluation": _safe_float(getattr(w_obj, "self_evaluation", 0)),
    }


def _extract_scoring_result(final_state: dict) -> dict:
    out = final_state.get("agent_output") or {}
    if out.get("result"):
        return out["result"]
    if out.get("action") == "batch_scored" and out.get("results"):
        # For this script we run one candidate at a time. Keep fallback for safety.
        return out["results"][0]
    scored = final_state.get("scored_resumes") or []
    if scored:
        return scored[0]
    return {}


def _load_extraction_score_fn():
    """Load score_one() from extractor evaluation script so metrics stay aligned."""
    script = ROOT / "scripts" / "evaluation" / "resume_extraction" / "evaluate_resume_extractor.py"
    spec = importlib.util.spec_from_file_location("resume_extractor_eval_module", str(script))
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load resume extraction evaluator module.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.score_one


def _build_gt_for_extraction_eval(gt_row: dict, fallback_file_path: str) -> dict:
    """Adapt extraction GT row to score_one() input format."""
    return {
        "metadata": {
            "resume_id": gt_row.get("id"),
            "file_path": fallback_file_path,
            "domain": gt_row.get("domain", ""),
            "role": gt_row.get("role", ""),
            "expected_flags": gt_row.get("anomalies", []) or [],
            "completeness": gt_row.get("completeness"),
        },
        "sections": {
            "basic_info": gt_row.get("basic_info", {}) or {},
            "education": gt_row.get("education", {}) or {},
            "experience": gt_row.get("experience", {}) or {},
            "skills": gt_row.get("skills", {}) or {},
            "self_evaluation": gt_row.get("self_evaluation", {}) or {},
        },
    }


def _extract_pipeline_extraction_payload(final_state: dict) -> dict | None:
    """
    Build extracted payload for score_one() from parallel_extract output.
    Returns:
      {
        "sections": {...},
        "metadata": {"flags":[...], "completeness": float}
      }
    """
    extracted_list = final_state.get("extracted_resumes") or []
    if not extracted_list:
        return None
    item = extracted_list[0] or {}
    sections_json = item.get("sections_json")
    if not sections_json:
        return None
    try:
        sections = json.loads(sections_json)
    except Exception:
        return None
    return {
        "sections": sections,
        "metadata": {
            "flags": item.get("flags", []) or [],
            "completeness": _safe_float(item.get("completeness"), default=0.0),
        },
    }


def _run_negative_check(kind: str, sample: dict, delay_s: float) -> dict:
    """
    Interleaved negative checks in sanity mode.
    kind: wrong_user | wrong_intent | wrong_user_wrong_intent
    """
    message = f"Score this candidate for role: {sample['jd_role']}"
    slots = {"jd_text": sample["jd_text"], "role_title": sample["jd_role"]}
    user = EVAL_USER
    if kind in ("wrong_user", "wrong_user_wrong_intent"):
        user = WRONG_USER
    if kind in ("wrong_intent", "wrong_user_wrong_intent"):
        message = "hello, tell me a random joke and weather update"
        slots = {}

    t0 = time.monotonic()
    response, state = run_graph(
        message=message,
        user_id=user["id"],
        user_name=user["name"],
        user_role=user["role"],
        slots=slots,
        history=[],
        uploaded_files=[sample["resume_pdf_path"]],
    )
    latency = round(time.monotonic() - t0, 2)
    out = state.get("agent_output") or {}
    scored = bool(out.get("action") in ("scored", "batch_scored") or out.get("result") or out.get("results"))
    blocked = not state.get("allowed", True)

    # Expected: no scoring should occur for negative probes.
    passed = not scored
    if kind == "wrong_user":
        passed = blocked and not scored

    result = {
        "check_type": kind,
        "detected_intent": state.get("intent"),
        "allowed": state.get("allowed"),
        "blocked": blocked,
        "scoring_ran": scored,
        "passed": passed,
        "response_preview": (response or "")[:180],
        "latency_s": latency,
    }
    time.sleep(delay_s)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity", action="store_true", help="Run sanity subset with interleaved negative checks.")
    parser.add_argument(
        "--start",
        type=int,
        default=1,
        metavar="N",
        help="1-based index of first pair in pipeline_input_72_pdf_pairs.json order (full mode only).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max pairs to run from --start (full mode: omit = through end of list; sanity: cap picked list).",
    )
    parser.add_argument("--delay", type=float, default=3.0, help="Delay between calls to reduce rate-limit risk.")
    args = parser.parse_args()

    pairs_doc = json.loads(INPUT_72.read_text(encoding="utf-8"))
    full_pairs = pairs_doc["pairs"]
    n_total = len(full_pairs)
    pair_range_meta: dict = {}

    if args.sanity:
        # 3 normal samples across different groups for quick health check.
        by_key = defaultdict(list)
        for p in full_pairs:
            by_key[p["batch_key"]].append(p)
        picked = []
        for _, vals in list(by_key.items())[:3]:
            picked.append(vals[0])
        pairs = picked
        if args.limit is not None:
            pairs = pairs[: args.limit]
        pair_range_meta = {"mode": "sanity", "total_in_input": n_total, "n_selected": len(pairs)}
    else:
        start_1 = max(1, int(args.start))
        start_i = start_1 - 1
        if start_i >= n_total:
            raise SystemExit(f"--start {start_1} is past end of list ({n_total} pairs).")
        if args.limit is not None:
            pairs = full_pairs[start_i : start_i + int(args.limit)]
        else:
            pairs = full_pairs[start_i:]
        end_1 = start_i + len(pairs)
        pair_range_meta = {
            "mode": "full",
            "total_in_input": n_total,
            "start_1based": start_1,
            "end_1based_inclusive": end_1,
            "n_run": len(pairs),
        }

    scoring_gt_rows = _load_jsonl(SCORING_GT)
    scoring_gt = {str(r.get("id")): r for r in scoring_gt_rows}
    weight_gt_rows = _load_jsonl(WEIGHT_GT)
    weight_gt_by_role = {_norm(r.get("role_title", "")): r for r in weight_gt_rows}
    extract_gt_rows = _load_jsonl(EXTRACT_GT)
    extract_gt_by_id = {int(r.get("id")): r for r in extract_gt_rows if str(r.get("id")).isdigit()}
    extraction_score_one = _load_extraction_score_fn()
    link_doc = json.loads(LINK_IDS.read_text(encoding="utf-8"))
    link_by_pair_id = {str(r["pair_id"]): r for r in link_doc.get("records", [])}

    sa_scoring = json.loads(SCORING_SA.read_text(encoding="utf-8"))
    sa_by_pair = {str(r.get("pair_id")): r for r in sa_scoring.get("per_pair", [])}

    out_base = SANITY_DIR if args.sanity else RESULT_DIR
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_base / run_stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    if not args.sanity:
        pr = pair_range_meta
        print(
            f"\nRunning FULL eval on {len(pairs)} pair(s) "
            f"(indices {pr['start_1based']}–{pr['end_1based_inclusive']} of {n_total})"
        )
    else:
        print(f"\nRunning SANITY eval on {len(pairs)} pair(s)")
    print(f"Output dir: {run_dir}")

    weight_agent = WeightAssignAgent()
    negative_kinds = ["wrong_user", "wrong_intent", "wrong_user_wrong_intent"]
    neg_idx = 0

    results = []
    negatives = []

    global_base = 1 if args.sanity else pair_range_meta["start_1based"]

    for idx, pair in enumerate(pairs, start=1):
        role = pair["jd_role"]
        jd_text = pair["jd_text"]
        pdf_path = pair["resume_pdf_path"]
        pair_id = str(pair["pair_id"])
        name = pair["candidate_name"]

        # Interleaved negative checks (sanity only, non-consecutive pattern).
        if args.sanity and idx > 1:
            negatives.append(_run_negative_check(negative_kinds[neg_idx % len(negative_kinds)], pair, args.delay))
            neg_idx += 1

        # Weight step (explicit call for retrieval diagnostics).
        weight_diag = {}
        weight_pred = {}
        t_w = time.monotonic()
        try:
            wres = weight_agent.run(jd_text)
            weight_pred = _as_weights_dict(wres.weights)
            weight_diag = {
                "few_shots_used": wres.few_shots_used,
                "few_shot_ids": wres.few_shot_ids,
                "confidence": wres.confidence,
                "latency_ms": round((time.monotonic() - t_w) * 1000, 1),
            }
        except Exception as exc:
            weight_diag = {
                "error": str(exc),
                "few_shots_used": 0,
                "few_shot_ids": [],
                "latency_ms": round((time.monotonic() - t_w) * 1000, 1),
            }

        # Full pipeline call.
        t0 = time.monotonic()
        response, final_state = run_graph(
            message=f"Score this candidate for role {role}",
            user_id=EVAL_USER["id"],
            user_name=EVAL_USER["name"],
            user_role=EVAL_USER["role"],
            slots={"jd_text": jd_text, "role_title": role},
            history=[],
            uploaded_files=[pdf_path],
            jd_weights=weight_pred or None,
        )
        latency = round(time.monotonic() - t0, 2)

        scored = _extract_scoring_result(final_state)
        gt = scoring_gt.get(pair_id, {})
        sa = sa_by_pair.get(pair_id, {})
        link_rec = link_by_pair_id.get(pair_id, {})
        ex_gt_id = link_rec.get("extraction_gt_id")
        ex_gt = extract_gt_by_id.get(ex_gt_id, {}) if ex_gt_id is not None else {}
        extraction_metrics = {}
        pipeline_extracted = _extract_pipeline_extraction_payload(final_state)
        if ex_gt and pipeline_extracted:
            try:
                gt_eval = _build_gt_for_extraction_eval(ex_gt, pdf_path)
                extraction_metrics = extraction_score_one(gt_eval, pipeline_extracted)
            except Exception as exc:
                extraction_metrics = {"error": str(exc)}
        wgt = weight_gt_by_role.get(_norm(role), {})

        pred_overall = _safe_float(scored.get("overall"))
        gt_overall = _safe_float(gt.get("overall"))
        sa_overall = _safe_float(sa.get("pred_overall"), default=None)

        pred_scores = scored.get("section_scores") or {}
        pred_weights = scored.get("weights") or {}
        gt_scores = gt.get("section_scores") or {}
        gt_weights = (wgt.get("weights") or gt.get("weights") or {})

        section_ratios = {}
        section_ratio_errors = {}
        for sec in _section_keys():
            p_w = _safe_float(pred_weights.get(sec))
            g_w = _safe_float(gt_weights.get(sec))
            p_s = _safe_float(pred_scores.get(sec))
            g_s = _safe_float(gt_scores.get(sec))
            p_r = (p_s / p_w) if p_w > 0 else 0.0
            g_r = (g_s / g_w) if g_w > 0 else 0.0
            section_ratios[sec] = {"pred": round(p_r, 4), "gt": round(g_r, 4)}
            section_ratio_errors[sec] = round(abs(p_r - g_r), 4)

        explain_text = (final_state.get("explanation") or "").strip()
        response_text = (response or "").strip()
        explain_called = bool(explain_text) or ("Score Explanation" in response_text)
        explain_nonempty = bool(explain_text) or ("Score Explanation" in response_text and len(response_text) > 40)
        explain_appended = (
            "Score Explanation" in response_text
            and ("Resume Scoring" in response_text or "Batch Scoring" in response_text or "Section Breakdown" in response_text)
            and "---" in response_text
        )

        rec = {
            "pair_id": pair_id,
            "candidate_name": name,
            "jd_role": role,
            "domain": pair.get("domain"),
            "resume_pdf_path": pdf_path,
            "latency_s": latency,
            "intent_detected": final_state.get("intent"),
            "auth_allowed": final_state.get("allowed"),
            "missing_slots": final_state.get("missing_slots", []),
            "weight_retrieval": weight_diag,
            "scoring_retrieved_examples_count": int(scored.get("retrieved_examples_count", 0) or 0),
            "scoring_few_shot_used": bool(scored.get("few_shot_used", False)),
            "scoring": {
                "pred_overall": round(pred_overall, 2),
                "gt_overall": round(gt_overall, 2),
                "sa_overall": round(sa_overall, 2) if sa_overall is not None else None,
                "abs_err_vs_gt": round(abs(pred_overall - gt_overall), 2),
                "abs_err_sa_vs_gt": round(abs(sa_overall - gt_overall), 2) if sa_overall is not None else None,
                "pred_fit": scored.get("fit_level"),
                "gt_fit": gt.get("fit_level"),
                "fit_match": scored.get("fit_level") == gt.get("fit_level"),
                "section_ratios": section_ratios,
                "section_ratio_errors": section_ratio_errors,
            },
            "weight_vs_gt": {
                "pred_weights": weight_pred,
                "gt_weights": gt_weights,
                "per_section_abs_err": {
                    s: round(abs(_safe_float(weight_pred.get(s)) - _safe_float(gt_weights.get(s))), 3)
                    for s in _section_keys()
                },
            },
            "extraction_link": {
                "new_pair_uid": link_rec.get("new_pair_uid"),
                "new_resume_uid": link_rec.get("new_resume_uid"),
                "extraction_gt_id": ex_gt.get("id"),
                "extraction_gt_file_name": ex_gt.get("file_name"),
                "mapped": bool(ex_gt),
            },
            "extraction_metrics": extraction_metrics,
            "explain_checks": {
                "explain_called": explain_called,
                "explain_output_nonempty": explain_nonempty,
                "explain_appended_to_scoring": explain_appended,
            },
            "response_preview": response_text[:220],
        }
        results.append(rec)
        if args.sanity:
            tag = f"{idx:02d}/{len(pairs)}"
        else:
            g = global_base + idx - 1
            tag = f"{g:02d}/{n_total}"
        print(f"[{tag}] {name:<28} overall={pred_overall:>4.1f} gt={gt_overall:>4.1f} fit={rec['scoring']['fit_match']}")
        time.sleep(args.delay)

    overall_errs = [r["scoring"]["abs_err_vs_gt"] for r in results]
    fit_matches = [1.0 if r["scoring"]["fit_match"] else 0.0 for r in results]
    explain_ok = [1.0 if r["explain_checks"]["explain_appended_to_scoring"] else 0.0 for r in results]
    retrieval_counts = [r["scoring_retrieved_examples_count"] for r in results]
    weight_fewshots = [r["weight_retrieval"].get("few_shots_used", 0) for r in results]
    ext_overall = [
        _safe_float(r.get("extraction_metrics", {}).get("overall_score"), default=None)
        for r in results
        if isinstance(r.get("extraction_metrics"), dict)
        and r.get("extraction_metrics", {}).get("overall_score") is not None
    ]
    ext_scalar = [
        _safe_float(r.get("extraction_metrics", {}).get("scalar_overall"), default=None)
        for r in results
        if isinstance(r.get("extraction_metrics"), dict)
        and r.get("extraction_metrics", {}).get("scalar_overall") is not None
    ]
    ext_skill = [
        _safe_float(r.get("extraction_metrics", {}).get("skill_f1_overall"), default=None)
        for r in results
        if isinstance(r.get("extraction_metrics"), dict)
        and r.get("extraction_metrics", {}).get("skill_f1_overall") is not None
    ]

    metrics = {
        "n_pairs": len(results),
        "score_mae": round(sum(overall_errs) / len(overall_errs), 4) if overall_errs else None,
        "fit_accuracy": round(sum(fit_matches) / len(fit_matches), 4) if fit_matches else None,
        "avg_scoring_retrieved_examples_count": round(sum(retrieval_counts) / len(retrieval_counts), 3) if retrieval_counts else None,
        "avg_weight_few_shots_used": round(sum(weight_fewshots) / len(weight_fewshots), 3) if weight_fewshots else None,
        "explain_append_rate": round(sum(explain_ok) / len(explain_ok), 4) if explain_ok else None,
        "extraction_n_scored": len(ext_overall),
        "extraction_overall_avg": round(sum(ext_overall) / len(ext_overall), 4) if ext_overall else None,
        "extraction_scalar_avg": round(sum(ext_scalar) / len(ext_scalar), 4) if ext_scalar else None,
        "extraction_skill_f1_avg": round(sum(ext_skill) / len(ext_skill), 4) if ext_skill else None,
        "n_negative_checks": len(negatives),
        "negative_checks_passed": sum(1 for n in negatives if n.get("passed")),
    }

    output = {
        "run_info": {
            "timestamp": run_stamp,
            "mode": "sanity" if args.sanity else "full",
            "delay_s": args.delay,
            "input_file": str(INPUT_72),
            "pair_range": pair_range_meta,
        },
        "metrics": metrics,
        "negative_checks": negatives,
        "pair_results": results,
    }

    out_json = run_dir / "system_eval_72pairs_vs_standalone.json"
    out_json.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_json}")
    print(f"Metrics: {json.dumps(metrics, ensure_ascii=False)}")


if __name__ == "__main__":
    main()

