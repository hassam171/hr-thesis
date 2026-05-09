"""
Re-run 4 problematic pipeline pairs and merge back into the combined result.

Targets:
  cal_015  Khalid Mehmood  — text, solo  (CRASH pred=0)
  cal_036  Talha Baig      — text, solo  (near-crash pred=0.70, GT=9.5)
  cal_045  Bilal Amir      — text, solo  (CRASH pred=0)
  cross_094 Ali Raza       — PDF, solo   (over-scored pred=4.18, GT=0)

After re-run, removes old entries for these IDs from
evaluations/pipeline/results/pipeline_eval_combined_20260421.json
and inserts the new results, then saves in place.
"""
from __future__ import annotations

import json, os, re, sys, tempfile, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.graph.main_graph import run_graph
from src.agents.weight_assign_agent import WeightAssignAgent
from src.graph.nodes.parallel_extract_node import _extract_from_path

GT_TEXT   = Path(__file__).parent / "gt_text_candidates.jsonl"
GT_PDF    = Path(__file__).parent / "gt_pdf_candidates.jsonl"
INPUT     = ROOT / "data" / "ground_truth" / "scoring" / "input.jsonl"
JD_DIR    = ROOT / "data" / "ground_truth" / "scoring" / "jd_texts"
RESUME_DIR = ROOT / "data" / "datasets" / "resumes"
COMBINED  = ROOT / "evaluations" / "pipeline" / "results" / "pipeline_eval_combined_20260421.json"

EVAL_USER_ID, EVAL_USER_NAME, EVAL_USER_ROLE = 6, "Nadia Hussain", "HR"
TARGET_IDS = {"cal_015", "cal_036", "cal_045", "cross_094"}


def jd_slug(role: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", role.lower()).strip("_")[:60]


def load_jd(role: str) -> str:
    p = JD_DIR / f"{jd_slug(role)}.txt"
    return p.read_text(encoding="utf-8") if p.exists() else f"Job title: {role}"


def build_pdf_map() -> dict:
    m = {}
    for p in RESUME_DIR.rglob("*.pdf"):
        stem = re.sub(r"_\d{10,}$", "", p.stem).replace("_", " ").lower().strip()
        m[stem] = p
    return m


def find_pdf(pdf_map: dict, name: str) -> Path | None:
    n = re.sub(r"[^a-z ]", "", name.lower()).strip()
    if n in pdf_map:
        return pdf_map[n]
    parts = n.split()
    return next((v for k, v in pdf_map.items() if parts and all(t in k for t in parts[:2])), None)


def get_weights(wa: WeightAssignAgent, jd_text: str) -> dict | None:
    try:
        wr = wa.run(jd_text)
        w  = wr.weights
        return {"basic_info": w.basic_info, "skills": w.skills,
                "experience": w.experience, "education": w.education,
                "self_evaluation": w.self_evaluation}
    except Exception as e:
        print(f"  Weight agent failed: {e}")
        return None


def extract_scored(agent_out: dict, name: str) -> dict:
    if agent_out.get("action") == "batch_scored":
        for r in (agent_out.get("results") or []):
            if r.get("candidate_name", "").lower() == name.lower():
                return r
        tok = name.lower().split()[0]
        for r in (agent_out.get("results") or []):
            if tok in r.get("candidate_name", "").lower():
                return r
        return {}
    return agent_out.get("result") or {}


def run_text_candidate(gt: dict, inp: dict, wa: WeightAssignAgent) -> dict:
    pid  = gt["id"]
    name = gt["candidate_name"]
    role = gt["jd_role"]
    jd_text = load_jd(role)
    weights = get_weights(wa, jd_text)

    resume_text = inp.get("resume_text", "") or f"Name: {name}\n"
    prefix = "rerun_" + re.sub(r"[^a-z0-9]", "_", name.lower())[:15] + "_"
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False,
                                     encoding="utf-8", prefix=prefix)
    tmp.write(resume_text); tmp.flush(); tmp.close()

    print(f"\n  [{pid}] {name} / {role}")
    print(f"  Resume: {len(resume_text)} chars")

    try:
        raw = _extract_from_path(tmp.name)
        pre_extracted = [{"name": name, "text": raw, "file_path": tmp.name}]
        t0 = time.monotonic()
        _, state = run_graph(
            message           = f"Score this candidate for {role}.",
            user_id           = EVAL_USER_ID,
            user_name         = EVAL_USER_NAME,
            user_role         = EVAL_USER_ROLE,
            slots             = {"jd_text": jd_text, "role_title": role,
                                 "resume_input_type": "single PDF",
                                 "jd_input_type": "text"},
            history           = [],
            uploaded_files    = [tmp.name],
            jd_weights        = weights,
            extracted_resumes = pre_extracted,
        )
        latency = time.monotonic() - t0
        agent_out = state.get("agent_output") or {}
        scored    = extract_scored(agent_out, name)
        pred      = scored.get("overall", 0.0)
        gt_score  = gt.get("overall", 0.0)
        status    = "OK" if pred > 0 else "CRASH"
        print(f"  GT={gt_score}  Pred={pred:.2f}  Delta={abs(pred-gt_score):.2f}  [{status}]  {latency:.0f}s")
        return {
            "pair_id": pid, "candidate": name, "jd_role": role,
            "source": "text", "run_mode": "single",
            "gt_overall": gt_score, "pred_overall": pred,
            "delta": round(abs(pred - gt_score), 4),
            "pred_fit": scored.get("fit_level", ""),
            "gt_fit": gt.get("fit_level", ""),
            "pred_scores": scored.get("section_scores", {}),
            "pred_weights": scored.get("weights", {}),
            "status": status, "latency_s": round(latency, 2),
        }
    except Exception as e:
        latency = time.monotonic() - t0
        print(f"  ERROR: {e}")
        return {
            "pair_id": pid, "candidate": name, "jd_role": role,
            "source": "text", "run_mode": "single",
            "gt_overall": gt.get("overall", 0.0), "pred_overall": 0.0,
            "delta": gt.get("overall", 0.0), "status": f"ERROR: {e}",
            "latency_s": round(latency, 2),
        }
    finally:
        try: os.unlink(tmp.name)
        except OSError: pass


def run_pdf_candidate(gt: dict, pdf_path: Path, wa: WeightAssignAgent) -> dict:
    pid  = gt["id"]
    name = gt["candidate_name"]
    role = gt["jd_role"]
    jd_text = load_jd(role)
    weights = get_weights(wa, jd_text)

    print(f"\n  [{pid}] {name} / {role}")
    print(f"  PDF: {pdf_path.name}")

    try:
        raw = _extract_from_path(str(pdf_path))
        pre_extracted = [{"name": name, "text": raw, "file_path": str(pdf_path)}]
        t0 = time.monotonic()
        _, state = run_graph(
            message           = f"Score this candidate for {role}.",
            user_id           = EVAL_USER_ID,
            user_name         = EVAL_USER_NAME,
            user_role         = EVAL_USER_ROLE,
            slots             = {"jd_text": jd_text, "role_title": role,
                                 "resume_input_type": "single PDF",
                                 "jd_input_type": "text"},
            history           = [],
            uploaded_files    = [str(pdf_path)],
            jd_weights        = weights,
            extracted_resumes = pre_extracted,
        )
        latency = time.monotonic() - t0
        agent_out = state.get("agent_output") or {}
        scored    = extract_scored(agent_out, name)
        pred      = scored.get("overall", 0.0)
        gt_score  = gt.get("overall", 0.0)
        status    = "OK" if pred > 0 else "CRASH"
        print(f"  GT={gt_score}  Pred={pred:.2f}  Delta={abs(pred-gt_score):.2f}  [{status}]  {latency:.0f}s")
        return {
            "pair_id": pid, "candidate": name, "jd_role": role,
            "file": pdf_path.name, "source": "pdf", "run_mode": "single",
            "gt_overall": gt_score, "pred_overall": pred,
            "delta": round(abs(pred - gt_score), 4),
            "pred_fit": scored.get("fit_level", ""),
            "gt_fit": gt.get("fit_level", ""),
            "pred_scores": scored.get("section_scores", {}),
            "pred_weights": scored.get("weights", {}),
            "status": status, "latency_s": round(latency, 2),
        }
    except Exception as e:
        latency = time.monotonic() - t0
        print(f"  ERROR: {e}")
        return {
            "pair_id": pid, "candidate": name, "jd_role": role,
            "file": pdf_path.name, "source": "pdf", "run_mode": "single",
            "gt_overall": gt.get("overall", 0.0), "pred_overall": 0.0,
            "delta": gt.get("overall", 0.0), "status": f"ERROR: {e}",
            "latency_s": round(latency, 2),
        }


def _avg(vals): return round(sum(vals) / len(vals), 4) if vals else 0.0


def _pearson(xs, ys):
    n = len(xs)
    if n < 2: return 0.0
    mx, my = sum(xs)/n, sum(ys)/n
    num = sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    den = (sum((x-mx)**2 for x in xs) * sum((y-my)**2 for y in ys))**0.5
    return round(num/den, 4) if den > 0 else 0.0


def main():
    gt_text_map = {r["id"]: r for r in (json.loads(l) for l in GT_TEXT.read_text(encoding="utf-8").splitlines() if l.strip())}
    gt_pdf_map  = {r["id"]: r for r in (json.loads(l) for l in GT_PDF.read_text(encoding="utf-8").splitlines() if l.strip())}
    inp_map     = {r["id"]: r for r in (json.loads(l) for l in INPUT.read_text(encoding="utf-8").splitlines() if l.strip())}
    pdf_map     = build_pdf_map()
    wa          = WeightAssignAgent()

    print(f"\n{'='*65}")
    print(f"  RE-RUN: {sorted(TARGET_IDS)}")
    print(f"{'='*65}")

    new_results: list[dict] = []

    # Text candidates
    for pid in ["cal_015", "cal_036", "cal_045"]:
        gt  = gt_text_map[pid]
        inp = inp_map.get(pid, {})
        new_results.append(run_text_candidate(gt, inp, wa))

    # PDF candidate
    gt094  = gt_pdf_map["cross_094"]
    pdf094 = find_pdf(pdf_map, gt094["candidate_name"])
    if pdf094:
        new_results.append(run_pdf_candidate(gt094, pdf094, wa))
    else:
        print("ERROR: PDF not found for cross_094")
        new_results.append({
            "pair_id": "cross_094", "candidate": gt094["candidate_name"],
            "status": "ERROR: PDF not found",
            "gt_overall": gt094.get("overall", 0.0), "pred_overall": 0.0,
            "delta": gt094.get("overall", 0.0),
        })

    # Merge into combined JSON
    combined = json.loads(COMBINED.read_text(encoding="utf-8"))
    kept = [r for r in combined["results"] if r["pair_id"] not in TARGET_IDS]
    merged = kept + new_results

    # Recompute metrics
    ok     = [r for r in merged if r.get("status") == "OK"]
    deltas = [r["delta"] for r in ok]
    preds  = [r["pred_overall"] for r in ok]
    gts    = [r["gt_overall"]   for r in ok]
    fit_ok = [r for r in ok if r.get("pred_fit") and r.get("gt_fit")]
    fit_acc = round(sum(r["pred_fit"] == r["gt_fit"] for r in fit_ok) / len(fit_ok), 4) if fit_ok else 0.0

    new_metrics = {
        "n_total":        len(merged),
        "n_ok":           len(ok),
        "n_crash":        len(merged) - len(ok),
        "mae":            _avg(deltas),
        "pearson_r":      _pearson(preds, gts),
        "fit_accuracy":   fit_acc,
        "n_bias_reports": combined["metrics"].get("n_bias_reports", 0),
        "elapsed_s":      combined["metrics"].get("elapsed_s", 0),
        "rerun_ids":      sorted(TARGET_IDS),
        "rerun_at":       datetime.now().strftime("%Y%m%d_%H%M%S"),
    }

    combined["metrics"] = new_metrics
    combined["results"] = merged

    COMBINED.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'='*65}")
    print(f"  RERUN COMPLETE — {len(ok)}/{len(merged)} OK")
    print(f"  MAE={new_metrics['mae']:.4f}  Pearson r={new_metrics['pearson_r']:.4f}  Fit acc={fit_acc:.2%}")
    print(f"  Combined file updated → {COMBINED}")
    print(f"{'='*65}")

    for r in new_results:
        old = next((x for x in combined["results"] if x["pair_id"] == r["pair_id"]), {})
        print(f"  {r['pair_id']}: old_pred={old.get('pred_overall','?')} → new_pred={r['pred_overall']}  status={r['status']}")


if __name__ == "__main__":
    main()
