"""
Dry run on previously crashed candidates:
  PDF:  cross_091 — Abeela Samreen (Mid-Level Full-Stack Engineer MERN)
  Text: cal_002   — Zara Ahmed      (single text candidate)

Tests the intent_node missing_slots fix + jd_input_type pre-fill.
"""
from __future__ import annotations
import json, os, re, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.graph.main_graph import run_graph
from src.graph.nodes.parallel_extract_node import _extract_from_path
from src.agents.weight_assign_agent import WeightAssignAgent

GT_PDF   = Path(__file__).parent / "gt_pdf_candidates.jsonl"
GT_TEXT  = Path(__file__).parent / "gt_text_candidates.jsonl"
INPUT    = ROOT / "data" / "ground_truth" / "scoring" / "input.jsonl"
JD_DIR   = ROOT / "data" / "ground_truth" / "scoring" / "jd_texts"
RESUME_DIR = ROOT / "data" / "datasets" / "resumes"

EVAL_USER_ID, EVAL_USER_NAME, EVAL_USER_ROLE = 6, "Nadia Hussain", "HR"


def jd_slug(role):
    return re.sub(r"[^a-z0-9]+", "_", role.lower()).strip("_")[:60]

def load_jd(role):
    p = JD_DIR / f"{jd_slug(role)}.txt"
    return p.read_text(encoding="utf-8") if p.exists() else f"Job title: {role}"

def build_pdf_map():
    m = {}
    for p in RESUME_DIR.rglob("*.pdf"):
        stem = re.sub(r"_\d{10,}$", "", p.stem).replace("_", " ").lower().strip()
        m[stem] = p
    return m

def find_pdf(pdf_map, name):
    n = re.sub(r"[^a-z ]", "", name.lower()).strip()
    if n in pdf_map: return pdf_map[n]
    parts = n.split()
    return next((v for k, v in pdf_map.items() if parts and all(t in k for t in parts[:2])), None)

def extract_scored(agent_out, name):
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


def run_test(label, name, role, jd_text, file_path, file_src, gt_score, is_batch=False):
    print(f"\n{'='*60}")
    print(f"  [{label}] {name}")
    print(f"  Role: {role}  GT={gt_score}  src={file_src}")

    wa = WeightAssignAgent()
    try:
        wr = wa.run(jd_text)
        w  = wr.weights
        weights = {"basic_info": w.basic_info, "skills": w.skills,
                   "experience": w.experience, "education": w.education,
                   "self_evaluation": w.self_evaluation}
        print(f"  Weights: sk={w.skills} ex={w.experience} ed={w.education}")
    except Exception as e:
        weights = None
        print(f"  Weights FAILED: {e}")

    raw = _extract_from_path(file_path)
    pre_extracted = [{"name": name, "text": raw, "file_path": file_path}]

    t0 = time.monotonic()
    _, state = run_graph(
        message        = f"Score this candidate for {role}.",
        user_id        = EVAL_USER_ID,
        user_name      = EVAL_USER_NAME,
        user_role      = EVAL_USER_ROLE,
        slots          = {"jd_text": jd_text, "role_title": role,
                          "resume_input_type": "multiple PDFs" if is_batch else "single PDF",
                          "jd_input_type": "text"},
        history        = [],
        uploaded_files = [file_path],
        jd_weights     = weights,
        extracted_resumes = pre_extracted,
    )
    latency = time.monotonic() - t0

    missing = state.get("missing_slots", [])
    agent_out = state.get("agent_output") or {}
    scored = extract_scored(agent_out, name)
    pred = scored.get("overall", 0.0)

    print(f"  missing_slots : {missing if missing else 'none'}")
    print(f"  action        : {agent_out.get('action', '?')}")
    print(f"  Pred={pred}  GT={gt_score}  Delta={abs(pred-gt_score):.2f}")
    print(f"  Status        : {'OK' if pred > 0 else 'CRASH'}")
    print(f"  Latency       : {latency:.1f}s")


def main():
    gt_pdf  = {r["id"]: r for r in (json.loads(l) for l in GT_PDF.read_text(encoding="utf-8").splitlines() if l.strip())}
    gt_text = {r["id"]: r for r in (json.loads(l) for r in [] for l in [])}
    gt_text = {r["id"]: r for r in (json.loads(l) for l in GT_TEXT.read_text(encoding="utf-8").splitlines() if l.strip())}
    inp_map = {r["id"]: r for r in (json.loads(l) for l in INPUT.read_text(encoding="utf-8").splitlines() if l.strip())}
    pdf_map = build_pdf_map()

    # ── crashed PDF: cross_091 Abeela Samreen for MERN ────────────────────────
    gt = gt_pdf["cross_091"]
    pdf = find_pdf(pdf_map, gt["candidate_name"])
    if pdf:
        run_test("PDF cross_091", gt["candidate_name"], gt["jd_role"],
                 load_jd(gt["jd_role"]), str(pdf), pdf.name, gt["overall"], is_batch=False)
    else:
        print("ERROR: PDF not found for cross_091")

    # ── crashed text: cal_002 Zara Ahmed ──────────────────────────────────────
    gt2 = gt_text["cal_002"]
    inp = inp_map.get("cal_002", {})
    resume_text = inp.get("resume_text", f"Name: {gt2['candidate_name']}\n")
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False,
                                     encoding="utf-8", prefix="sanity_cal002_")
    tmp.write(resume_text); tmp.flush(); tmp.close()
    try:
        run_test("TEXT cal_002", gt2["candidate_name"], gt2["jd_role"],
                 load_jd(gt2["jd_role"]), tmp.name, "temp.txt", gt2["overall"], is_batch=False)
    finally:
        os.unlink(tmp.name)

    print(f"\n{'='*60}")
    print("  CRASH DRY RUN COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
