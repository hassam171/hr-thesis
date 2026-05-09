"""
2-PDF batch sanity check: real_071 + real_072 (both Accounting Manager).

Verifies:
  - Batch mode triggers (2 resumes, same role)
  - Bias detection fires automatically after scoring
  - JD text loaded from jd_texts/<slug>.txt
  - Weights via WeightAssignAgent + ChromaDB, pre-computed -> retrieve_jd_weights excluded
  - sections_json flows from parallel_extract_node into scoring_node
  - Per-candidate scores extractable from batch agent_output["results"]
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.graph.main_graph import run_graph
from src.graph.nodes.parallel_extract_node import _extract_from_path
from src.agents.weight_assign_agent import WeightAssignAgent

GT_PDF     = Path(__file__).parent / "gt_pdf_candidates.jsonl"
JD_DIR     = ROOT / "data" / "ground_truth" / "scoring" / "jd_texts"
RESUME_DIR = ROOT / "data" / "datasets" / "resumes"

EVAL_USER_ID   = 6
EVAL_USER_NAME = "Nadia Hussain"
EVAL_USER_ROLE = "HR"

# 2 PDF candidates, same role -> batch mode + bias detection
SANITY_IDS = ["real_071", "real_072"]   # Abeela Samreen + Afzaal Hassan — Accounting Manager


def jd_slug(role: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", role.lower()).strip("_")[:60]


def load_jd_text(role: str) -> tuple[str, str]:
    path = JD_DIR / f"{jd_slug(role)}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8"), str(path)
    return f"Job title: {role}", "FALLBACK"


def build_pdf_map() -> dict[str, Path]:
    m: dict[str, Path] = {}
    for p in RESUME_DIR.rglob("*.pdf"):
        stem = re.sub(r"_\d{10,}$", "", p.stem).replace("_", " ").lower().strip()
        m[stem] = p
    return m


def find_pdf(pdf_map: dict[str, Path], candidate_name: str) -> Path | None:
    name = re.sub(r"[^a-z ]", "", candidate_name.lower()).strip()
    if name in pdf_map:
        return pdf_map[name]
    parts = name.split()
    return next((v for k, v in pdf_map.items() if parts and all(t in k for t in parts[:2])), None)


def extract_scored(agent_out: dict, name: str) -> dict:
    if agent_out.get("action") == "batch_scored":
        for r in (agent_out.get("results") or []):
            if r.get("candidate_name", "").lower() == name.lower():
                return r
        first_token = name.lower().split()[0]
        for r in (agent_out.get("results") or []):
            if first_token in r.get("candidate_name", "").lower():
                return r
        return {}
    return agent_out.get("result") or {}


def main():
    gt_map  = {r["id"]: r for r in (json.loads(l) for l in GT_PDF.read_text(encoding="utf-8").splitlines() if l.strip())}
    pdf_map = build_pdf_map()

    pairs = []
    for pid in SANITY_IDS:
        gt = gt_map.get(pid)
        if not gt:
            print(f"ERROR: {pid} not in gt_pdf_candidates.jsonl")
            continue
        pdf = find_pdf(pdf_map, gt["candidate_name"])
        if not pdf:
            print(f"ERROR: no PDF found for {gt['candidate_name']}")
            continue
        pairs.append((gt, pdf))

    if not pairs:
        print("No valid pairs — aborting.")
        return

    role    = pairs[0][0]["jd_role"]
    jd_text, jd_src = load_jd_text(role)

    print("\n" + "="*70)
    print(f"  SANITY — {len(pairs)} PDFs BATCH — role: {role}")
    print("="*70)
    print(f"  JD source : {jd_src}")
    print(f"  JD text   : {len(jd_text)} chars")
    print(f"  Preview   : {jd_text[:120].strip()}...")

    # Weights once for the role (ChromaDB + LLM)
    wa = WeightAssignAgent()
    cached_weights = None
    try:
        wr = wa.run(jd_text)
        w  = wr.weights
        cached_weights = {
            "basic_info": w.basic_info, "skills": w.skills,
            "experience": w.experience, "education": w.education,
            "self_evaluation": w.self_evaluation,
        }
        print(f"\n  [WEIGHTS]  WeightAssignAgent + ChromaDB")
        print(f"             sk={w.skills}  ex={w.experience}  ed={w.education}  bi={w.basic_info}  se={w.self_evaluation}")
        print(f"             sum={sum(cached_weights.values()):.1f}  (retrieve_jd_weights EXCLUDED from scoring)")
    except Exception as e:
        print(f"\n  [WEIGHTS]  FAILED: {e}")

    # Extract raw text from each PDF
    pre_extracted_all, uploaded_all = [], []
    for gt, pdf_path in pairs:
        raw = _extract_from_path(str(pdf_path))
        pre_extracted_all.append({"name": gt["candidate_name"], "text": raw, "file_path": str(pdf_path)})
        uploaded_all.append(str(pdf_path))
        print(f"\n  [{gt['id']}] {gt['candidate_name']}")
        print(f"    PDF      : {pdf_path.name}")
        print(f"    Raw text : {len(raw)} chars")
        print(f"    GT score : {gt['overall']}  ({gt['fit_level']})")

    # Single batch call for all candidates
    print(f"\n  [PIPELINE] BATCH call with {len(pairs)} resumes ...")
    t0 = time.monotonic()
    try:
        _, state = run_graph(
            message           = f"Score these candidates for {role}.",
            user_id           = EVAL_USER_ID,
            user_name         = EVAL_USER_NAME,
            user_role         = EVAL_USER_ROLE,
            slots             = {"jd_text": jd_text, "role_title": role, "resume_input_type": "multiple PDFs"},
            history           = [],
            uploaded_files    = uploaded_all,
            jd_weights        = cached_weights,
            extracted_resumes = pre_extracted_all,
        )
        latency = time.monotonic() - t0

        agent_out  = state.get("agent_output") or {}
        bias_dict  = state.get("bias_report")
        ext_state  = state.get("extracted_resumes") or []
        has_sections = any(r.get("sections_json") for r in ext_state)
        action     = agent_out.get("action", "?")

        print(f"\n  [STATE]")
        print(f"    agent_output action   : {action}")
        print(f"    sections_json present : {'YES' if has_sections else 'NO'}")
        print(f"    JD text in slots      : YES ({len(jd_text)} chars)")
        print(f"    Weights pre-computed  : {'YES' if cached_weights else 'NO'}")
        print(f"    Bias report present   : {'YES' if bias_dict else 'NO'}")
        print(f"    Total latency         : {latency:.1f}s")

        print(f"\n  [PER-CANDIDATE RESULTS]")
        for gt, pdf_path in pairs:
            name   = gt["candidate_name"]
            scored = extract_scored(agent_out, name)
            pred   = scored.get("overall", "MISSING")
            fit    = scored.get("fit_level", "—")
            secs   = scored.get("section_scores", {})
            wts    = scored.get("weights", {})
            delta  = round(abs(float(pred) - float(gt["overall"])), 2) if isinstance(pred, (int, float)) else "—"
            print(f"\n    {name}")
            print(f"      GT={gt['overall']} ({gt['fit_level']})  Pred={pred} ({fit})  Delta={delta}")
            print(f"      Sections : {secs}")
            print(f"      Weights  : {wts}")

        if bias_dict:
            print(f"\n  [BIAS REPORT]")
            print(f"    Fairness score : {bias_dict.get('fairness_score', '?')}")
            print(f"    Fairness label : {bias_dict.get('fairness_label', '?')}")
            flags = bias_dict.get("bias_flags") or []
            print(f"    Bias flags     : {flags if flags else 'none'}")
            cands = bias_dict.get("candidate_analysis") or []
            for c in cands:
                cname = c.get("candidate_name", "?")
                score = c.get("overall_score", "?")
                prot  = c.get("protected_attributes", {})
                print(f"    {cname}: score={score}  protected={prot}")
        else:
            print(f"\n  [BIAS REPORT] NOT generated (need >= 2 scored candidates)")

    except Exception as e:
        print(f"\n  [ERROR] {e}")
        import traceback; traceback.print_exc()

    print("\n" + "="*70)
    print("  SANITY COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
