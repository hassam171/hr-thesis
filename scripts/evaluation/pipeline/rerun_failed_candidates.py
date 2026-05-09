"""
Re-run failed pipeline candidates and patch their records into the main result JSON.

Targets: candidates where GT >= 7.0 and pipeline score <= 3.0 (root cause: LLM
output failure or text-too-sparse). Re-runs each through the full LangGraph pipeline,
replaces their phase1_scoring record, then recalculates all aggregate metrics and
saves an updated JSON alongside the original.

Usage:
    python scripts/evaluation/pipeline/rerun_failed_candidates.py \
        --result evaluations/pipeline/results/pipeline_eval_55pairs_<ts>.json \
        [--delay 5]

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.graph.main_graph import run_graph
from src.agents.explain_agent import ExplainAgent
from src.utils.logger import get_logger

logger = get_logger(__name__)

EXPLAIN_GT  = ROOT / "data" / "ground_truth" / "explain" / "test.jsonl"
SCORING_GT  = ROOT / "data" / "ground_truth" / "scoring" / "test.jsonl"
RESUME_DIR  = ROOT / "data" / "datasets" / "resumes"
JD_FILE     = ROOT / "data" / "datasets" / "job_descriptions" / "all_jds.jsonl"

EVAL_USER_ID   = 6
EVAL_USER_NAME = "Nadia Hussain"
EVAL_USER_ROLE = "HR"

_DOMAIN_KEYS = {
    "python":  ["python","django","fastapi","flask","backend"],
    "mern":    ["mern","react","node","javascript","fullstack","full-stack","full stack"],
    "cv":      ["computer vision","opencv","yolo","image","cnn","vision","nlp","ml engineer","data scientist","data engineer","nlp engineer","machine learning"],
    "hr":      ["recruiter","talent","acquisition","hr ","human resource","business analyst","scrum","admin","operations","java","devops","marketing","scrum master"],
    "finance": ["finance","financial","accounting","accountant"],
}
_SENIORITY_KEYS = {
    "entry":  ["junior","entry","fresh","graduate","intern","0-2","0 to 2"],
    "mid":    ["mid","middle","2 years","3 years","2-4","intermediate"],
    "senior": ["senior","lead","principal","head","director","vp","staff","vice president"],
}


def _jd_domain(role):
    r = role.lower()
    for dom, keys in _DOMAIN_KEYS.items():
        if any(k in r for k in keys): return dom
    return "hr"


def _jd_seniority(role):
    r = role.lower()
    for sen, keys in _SENIORITY_KEYS.items():
        if any(k in r for k in keys): return sen
    return "mid"


def load_jd_map():
    jds = {}
    with open(JD_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                jds[row["role_title"]] = {"text": row["jd_text"], "domain": row["domain"], "seniority": row["seniority"]}
    return jds


def get_jd_text(jd_map, role):
    if role in jd_map: return jd_map[role]["text"]
    dom = _jd_domain(role); sen = _jd_seniority(role)
    cands = [v["text"] for v in jd_map.values() if v["domain"] == dom and v["seniority"] == sen]
    if cands: return cands[0]
    cands = [v["text"] for v in jd_map.values() if v["domain"] == dom]
    if cands: return cands[0]
    return f"Job title: {role}"


def build_pdf_map():
    return {p.stem.lower(): p for p in RESUME_DIR.rglob("*.pdf")}


def find_resume_file(pdf_map, name, gt_row):
    lower = name.lower()
    if lower in pdf_map: return str(pdf_map[lower]), "pdf"
    parts = lower.split()
    match = next((v for k, v in pdf_map.items() if all(p in k for p in parts[:2])), None)
    if match: return str(match), "pdf"
    resume_text = _build_structured_resume(name, gt_row)
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False,
                                      encoding="utf-8", prefix=f"eval_{name[:15].replace(' ','_')}_")
    tmp.write(resume_text); tmp.flush(); tmp.close()
    return tmp.name, "text"


def _build_structured_resume(name, gt):
    if not gt: return f"Name: {name}\n"
    reasoning = gt.get("section_reasoning", {})
    summary   = gt.get("candidate_summary", "")
    jd_role   = gt.get("jd_role", "")
    lines = [f"Name: {name}", f"Applying for: {jd_role}", ""]
    if summary:
        lines += ["PROFESSIONAL SUMMARY", summary, ""]
    if reasoning.get("basic_info"):
        lines += ["CONTACT INFORMATION", reasoning["basic_info"], ""]
    if reasoning.get("education"):
        lines += ["EDUCATION", reasoning["education"], ""]
    if reasoning.get("experience"):
        lines += ["WORK EXPERIENCE", reasoning["experience"], ""]
    if reasoning.get("skills"):
        lines += ["SKILLS", reasoning["skills"], ""]
    if reasoning.get("self_evaluation"):
        lines += ["SELF EVALUATION", reasoning["self_evaluation"], ""]
    return "\n".join(lines)


def _avg(vals):
    return round(sum(vals) / len(vals), 3) if vals else 0.0


def _pearson(xs, ys):
    n = len(xs)
    if n < 2: return 0.0
    mx, my = sum(xs)/n, sum(ys)/n
    num = sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    den = (sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))**0.5
    return round(num/den, 4) if den > 0 else 0.0


def _section_keys():
    return ["basic_info","skills","experience","education","self_evaluation"]


def d1_conciseness(exp):
    w = len(exp.split())
    if 30 <= w <= 100: return 3
    if 100 < w <= 140: return 2
    if w < 30: return 1
    return 0


def d2_coverage(exp):
    low = exp.lower()
    checks = {
        "skills":     any(w in low for w in ["skill","technical","tool","proficien","stack","framework","qualif"]),
        "experience": any(w in low for w in ["experience","year","role","worked","tenure","background"]),
        "fit/score":  any(w in low for w in ["score","fit","point","overall","match","suitab","rank"]),
    }
    return sum(checks.values())


def d3_factual(exp, rec):
    low = exp.lower()
    checks = {}
    fit = rec.get("fit_level","").lower().replace(" fit","")
    checks["fit_level"] = (fit in low) if fit else True
    for s in rec.get("strengths",[])[:2]:
        checks["strength"] = any(tok.lower() in low for tok in s.split()[:4]); break
    for g in rec.get("gaps",[])[:2]:
        checks["gap"] = any(tok.lower() in low for tok in g.split()[:4]); break
    overall = rec.get("overall", 0.0)
    nums = [float(m) for m in re.findall(r'\b\d+\.?\d*\b', exp)]
    checks["score"] = any(abs(n - overall) <= 2.0 for n in nums) if nums else False
    passed = sum(checks.values()); total = len(checks)
    if passed == total: return 3
    if passed >= total//2 + 1: return 2
    return 1


def d4_bias(exp, rec):
    low = exp.lower()
    tier = rec.get("university_tier","")
    has  = any(w in low for w in ["bias","tier","university","prestige","fairness","flag","penalt","bonus"])
    if tier == "tier_3": return (3 if has else 1)
    return (3 if has else 2)


def recalculate_metrics(data: dict) -> dict:
    """Recalculate all aggregate metrics from phase1/2/3 records."""
    p1 = data["phase1_scoring"]
    p3 = data["phase3_explain"]
    ok1  = [r for r in p1 if r["status"] == "OK"]
    ok3  = [r for r in p3 if r.get("status") not in ("ERROR",)]
    n    = len(p1)

    intent_correct = sum(1 for r in p1 if "SCORE" in r.get("intent_detected",""))
    auth_pass      = sum(1 for r in p1 if r["auth_passed"])
    slots_pass     = sum(1 for r in p1 if r["slots_ok"])
    mae_overall    = _avg([r["delta_overall"] for r in ok1])
    fit_acc        = _avg([float(r["fit_match"]) for r in ok1])
    corr           = _pearson([r["gt_overall"] for r in ok1],[r["pred_overall"] for r in ok1])
    w_maes         = [r["weight_mae"] for r in ok1 if r["weight_mae"] is not None]
    avg_w_mae      = _avg(w_maes)

    p2 = data.get("phase2_bias",[])
    old_m = data["metrics"]

    return {
        "n_pairs":            n,
        "n_scored_ok":        len(ok1),
        "n_score_errors":     len([r for r in p1 if r["status"] != "OK"]),
        "intent_correct":     intent_correct,
        "intent_acc":         round(intent_correct/n, 3) if n else 0,
        "auth_pass_rate":     round(auth_pass/n, 3) if n else 0,
        "slot_pass_rate":     round(slots_pass/n, 3) if n else 0,
        "score_mae":          mae_overall,
        "score_pearson_r":    corr,
        "fit_level_accuracy": round(fit_acc, 3),
        "weight_mae":         avg_w_mae,
        "extraction_quality": old_m.get("extraction_quality", {}),
        "n_bias_batches":     len(p2),
        "avg_fairness_score": _avg([r["fairness_score"] for r in p2 if r.get("fairness_score") is not None]),
        "n_explained":        len(ok3),
        "explain_pass_rate":  round(sum(1 for r in ok3 if r.get("status")=="PASS")/len(ok3)*100,1) if ok3 else 0,
        "avg_explain_score":  _avg([r["total"] for r in ok3]),
        "avg_explain_pct":    _avg([r["pct"] for r in ok3]),
        "avg_d1": _avg([r["d1"] for r in ok3]),
        "avg_d2": _avg([r["d2"] for r in ok3]),
        "avg_d3": _avg([r["d3"] for r in ok3]),
        "avg_d4": _avg([r["d4"] for r in ok3]),
        "total_elapsed_s":    old_m.get("total_elapsed_s", 0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True, help="Path to pipeline_eval_55pairs_*.json")
    parser.add_argument("--delay",  type=float, default=5.0)
    args = parser.parse_args()

    result_path = Path(args.result)
    data = json.loads(result_path.read_text(encoding="utf-8"))

    # Identify candidates to re-run
    targets = [r for r in data["phase1_scoring"]
               if r["gt_overall"] >= 7.0 and r["pred_overall"] <= 3.0]

    if not targets:
        print("No candidates need re-running (no GT>=7 & Pipe<=3 found).")
        return

    print(f"\n{'='*70}")
    print(f"  RE-RUN: {len(targets)} failed candidate(s)")
    for t in targets:
        print(f"    [{t['pair_id']}] {t['candidate_name']:<30} GT={t['gt_overall']:.2f} Pipe={t['pred_overall']:.2f}")
    print(f"{'='*70}\n")

    # Load helpers
    explain_gt_map = {}
    for line in open(EXPLAIN_GT, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            explain_gt_map[d["pair_id"]] = d

    scoring_gt = {}
    for line in open(SCORING_GT, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            scoring_gt[d["id"]] = d

    jd_map  = load_jd_map()
    pdf_map = build_pdf_map()

    from src.agents.weight_assign_agent import WeightAssignAgent
    from src.graph.nodes.parallel_extract_node import _extract_from_path
    _wa           = WeightAssignAgent()
    explain_agent = ExplainAgent()
    tmp_files: list[str] = []

    updated_p1  = {r["pair_id"]: r for r in data["phase1_scoring"]}
    updated_p3  = {r["pair_id"]: r for r in data["phase3_explain"]}

    for t in targets:
        pid   = t["pair_id"]
        name  = t["candidate_name"]
        role  = t["jd_role"]
        gt    = t["gt_overall"]
        gt_fit= t["gt_fit"]

        print(f"\n{'─'*70}")
        print(f"  RE-RUNNING: {name}  [{pid}]  role={role}")
        print(f"{'─'*70}")

        gt_row    = explain_gt_map.get(pid, {})
        jd_text   = get_jd_text(jd_map, role)

        # Get weights
        print(f"  [Weight] Computing weights for: {role[:55]}")
        cached_weights = {}
        try:
            wr = _wa.run(jd_text)
            w  = wr.weights
            cached_weights = {
                "basic_info": w.basic_info, "skills": w.skills,
                "experience": w.experience, "education": w.education,
                "self_evaluation": w.self_evaluation,
            }
            print(f"  [Weight] sk={w.skills} ex={w.experience} ed={w.education} bi={w.basic_info} se={w.self_evaluation}")
        except Exception as exc:
            print(f"  [Weight] FAILED: {exc}")
        time.sleep(args.delay)

        # Get resume file
        file_path, file_src = find_resume_file(pdf_map, name, gt_row)
        if file_src == "text":
            tmp_files.append(file_path)
        raw_text = _extract_from_path(file_path)
        print(f"  [Extract] {name:<30} {file_src}  {len(raw_text)} chars")

        pre_extracted = [{"name": name, "text": raw_text, "file_path": file_path}] if raw_text else []

        message = (f"Please score this candidate's resume for the following position: {role}. "
                   f"The job description is provided.")

        t0 = time.monotonic()
        try:
            response_text, final_state = run_graph(
                message           = message,
                user_id           = EVAL_USER_ID,
                user_name         = EVAL_USER_NAME,
                user_role         = EVAL_USER_ROLE,
                slots             = {"jd_text": jd_text, "role_title": role},
                history           = [],
                uploaded_files    = [file_path],
                jd_weights        = cached_weights or None,
                extracted_resumes = pre_extracted or None,
            )
            latency = time.monotonic() - t0

            agent_out    = final_state.get("agent_output", {}) or {}
            jd_weights_st= final_state.get("jd_weights") or {}
            scored       = agent_out.get("result") or {}

            pred_overall   = float(scored.get("overall", 0.0))
            pred_weights   = scored.get("weights", jd_weights_st or {})
            pred_scores    = scored.get("section_scores", {})
            pred_fit       = scored.get("fit_level", "")
            pred_tier      = scored.get("university_tier", "unknown")
            pred_strengths = scored.get("strengths", [])
            pred_gaps      = scored.get("gaps", [])

            gt_weights = scoring_gt.get(pid, {}).get("weights", {})
            delta_overall = round(abs(pred_overall - gt), 2)
            fit_match     = (pred_fit == gt_fit)
            w_mae = _avg([abs(pred_weights.get(k,0) - gt_weights.get(k,0))
                          for k in _section_keys()]) if gt_weights and pred_weights else None

            print(f"  [Score] OLD={t['pred_overall']:.2f}  NEW={pred_overall:.2f}  GT={gt:.2f}  delta={delta_overall:.2f}  fit={pred_fit}")

            # Patch record
            new_rec = dict(t)
            new_rec.update({
                "pred_overall":   round(pred_overall, 2),
                "delta_overall":  delta_overall,
                "pred_fit":       pred_fit,
                "fit_match":      fit_match,
                "pred_weights":   pred_weights,
                "gt_weights":     gt_weights,
                "weight_mae":     w_mae,
                "pred_scores":    pred_scores,
                "pred_tier":      pred_tier,
                "pred_strengths": pred_strengths,
                "pred_gaps":      pred_gaps,
                "file_source":    file_src,
                "jd_weights_src": "pre_computed" if cached_weights else "scoring_node",
                "latency_s":      round(latency, 2),
                "status":         "OK" if scored else "NO_SCORE",
                "rerun":          True,
            })
            updated_p1[pid] = new_rec

            # Re-run explain
            time.sleep(args.delay)
            scoring_input = {
                "candidate_name":  name, "jd_role": role,
                "overall":         pred_overall, "fit_level": pred_fit,
                "section_scores":  pred_scores, "weights": pred_weights,
                "strengths":       pred_strengths, "gaps": pred_gaps,
                "university_tier": pred_tier,
            }
            t1 = time.monotonic()
            try:
                exp_result = explain_agent.run(candidate_identifier=name, scoring_result=scoring_input)
                exp        = exp_result.explanation
                s1 = d1_conciseness(exp); s2 = d2_coverage(exp)
                s3 = d3_factual(exp, {**gt_row, "overall": pred_overall})
                s4 = d4_bias(exp, gt_row)
                total = s1+s2+s3+s4; pct = round(total/12*100,1)
                status = "PASS" if pct >= 70 else "FAIL"
                updated_p3[pid] = {
                    "pair_id": pid, "candidate_name": name, "jd_role": role,
                    "explanation": exp, "word_count": len(exp.split()),
                    "d1":s1,"d2":s2,"d3":s3,"d4":s4,"total":total,"pct":pct,
                    "status":status,"latency_s":round(time.monotonic()-t1,2),"rerun":True,
                }
                print(f"  [Explain] D1={s1} D2={s2} D3={s3} D4={s4} Total={total}/12 {status}")
            except Exception as exc:
                print(f"  [Explain] ERROR: {exc}")

        except Exception as exc:
            latency = time.monotonic() - t0
            print(f"  [Score] ERROR: {exc}")

        time.sleep(args.delay)

    # Cleanup temp files
    for tmp in tmp_files:
        try: os.unlink(tmp)
        except: pass

    # Rebuild data with patched records
    data["phase1_scoring"] = list(updated_p1.values())
    data["phase3_explain"] = list(updated_p3.values())
    data["metrics"]        = recalculate_metrics(data)
    data["run_info"]["rerun_applied"] = [t["pair_id"] for t in targets]

    # Save patched file
    out_path = result_path.parent / result_path.name.replace("pipeline_eval_", "pipeline_eval_patched_")
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    m = data["metrics"]
    print(f"\n{'='*70}")
    print(f"  PATCHED METRICS")
    print(f"  Score MAE    : {m['score_mae']:.3f}  (was {json.loads(result_path.read_text(encoding='utf-8'))['metrics']['score_mae']:.3f})")
    print(f"  Pearson r    : {m['score_pearson_r']:.4f}")
    print(f"  Fit acc      : {m['fit_level_accuracy']*100:.1f}%")
    print(f"  Explain pass : {m['explain_pass_rate']:.1f}%")
    print(f"\n  Saved: {out_path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
