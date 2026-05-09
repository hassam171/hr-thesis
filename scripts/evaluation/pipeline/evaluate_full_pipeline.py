"""
Full End-to-End Pipeline Evaluation — 55 Resume-JD Pairs

Tests the complete multi-agent system through the LangGraph orchestrator:

  Phase 1 (per-candidate):
    run_graph() → intent_node → auth_node → slot_check_node
              → scoring_fanout → [parallel_weight_node ‖ parallel_extract_node]
              → scoring_node

  Phase 2 (per-role batch):
    BiasAgent.run(batch)   — candidates grouped by jd_role

  Phase 3 (per-candidate):
    ExplainAgent.run()     — per-candidate explanation + D1-D4 rubric

Metrics reported:
  Pipeline health  — intent accuracy, auth pass-rate, slot pass-rate
  Weight accuracy  — MAE vs GT per section + overall
  Score accuracy   — overall MAE, Pearson r, fit-level accuracy
  Bias coverage    — fairness scores per batch
  Explanation      — D1-D4 rubric pass rate

Usage:
    python scripts/evaluation/pipeline/evaluate_full_pipeline.py
    python scripts/evaluation/pipeline/evaluate_full_pipeline.py --sanity   (5 pairs)
    python scripts/evaluation/pipeline/evaluate_full_pipeline.py --delay 4

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import json
import csv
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
from src.agents.bias_agent import BiasAgent
from src.agents.explain_agent import ExplainAgent
from src.utils.logger import get_logger


logger = get_logger(__name__)

# ── paths ─────────────────────────────────────────────────────────────────────
EXPLAIN_GT      = ROOT / "data" / "ground_truth" / "explain"  / "test.jsonl"
SCORING_GT      = ROOT / "data" / "ground_truth" / "scoring"  / "test.jsonl"
SCORING_INPUT   = ROOT / "data" / "ground_truth" / "scoring"  / "input.jsonl"
EXTRACTION_EVAL_DIR = ROOT / "evaluations" / "resume_extraction" / "results"
SCORING_EVAL_DIR    = ROOT / "evaluations" / "scoring"  / "results"
WEIGHT_EVAL_DIR     = ROOT / "evaluations" / "weight_assignment" / "results"
JD_FILE         = ROOT / "data" / "datasets"     / "job_descriptions" / "all_jds.jsonl"
RESUME_DIR      = ROOT / "data" / "datasets"     / "resumes"
PDF_MAP_CSV     = ROOT / "data" / "ground_truth" / "scoring" / "pdf_candidate_mapping_template.csv"
OUT_DIR         = ROOT / "evaluations"           / "pipeline" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Known-bad candidates from previous run — used for pre-run sanity check
SANITY_NAMES = ["Sara Malik", "Awais Rafi", "Abeela Samreen", "Asif Hussain"]

# ── authenticated HR user (real DB row) ───────────────────────────────────────
EVAL_USER_ID   = 6
EVAL_USER_NAME = "Nadia Hussain"
EVAL_USER_ROLE = "HR"

# ── unauthorised user for auth gate test ──────────────────────────────────────
UNAUTH_USER_ID   = 8
UNAUTH_USER_NAME = "Zara Khan"
UNAUTH_USER_ROLE = "Finance"

# ── domain keyword → seniority fallback JD lookup ────────────────────────────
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


def _jd_domain(role: str) -> str:
    r = role.lower()
    for dom, keys in _DOMAIN_KEYS.items():
        if any(k in r for k in keys):
            return dom
    return "hr"


def _jd_seniority(role: str) -> str:
    r = role.lower()
    for sen, keys in _SENIORITY_KEYS.items():
        if any(k in r for k in keys):
            return sen
    return "mid"


def _name_key(s: str) -> str:
    """Normalise a name or file stem to a lookup key.
    Strips Windows numeric suffixes (_638439755417548887), underscores → spaces,
    lowercases, strips whitespace."""
    s = re.sub(r"_\d{10,}$", "", Path(s).stem)
    return s.replace("_", " ").strip().lower()


def load_extraction_results() -> dict[str, dict]:
    """
    Load pre-computed per-candidate extraction metrics from the latest
    standalone extractor eval JSON in evaluations/resume_extraction/results/.
    Returns {normalised_name: per_candidate_result_dict}.
    Merges all result files so every evaluated candidate is covered.
    """
    index: dict[str, dict] = {}
    files = sorted(EXTRACTION_EVAL_DIR.glob("resume_eval_*.json"))
    for fp in files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            for r in data.get("results", []):
                key = _name_key(r.get("file_name", ""))
                if key:
                    index[key] = r
        except Exception:
            pass
    return index


def load_standalone_scoring() -> dict[str, dict]:
    """
    Load per-pair predictions from the latest standalone scoring eval
    (55-pair few-shot result).  Returns {pair_id: per_pair_dict}.
    Falls back to any scoring eval file if 55-pair not found.
    """
    # Prefer the 55-pair few-shot file, then any scoring eval, newest first
    files = sorted(SCORING_EVAL_DIR.glob("scoring_eval_55pairs_few_shot*.json"), reverse=True)
    if not files:
        files = sorted(SCORING_EVAL_DIR.glob("scoring_eval_*.json"), reverse=True)
    for fp in files:
        try:
            data  = json.loads(fp.read_text(encoding="utf-8"))
            pairs = data.get("per_pair", [])
            if pairs:
                return {p["pair_id"]: p for p in pairs if p.get("pair_id")}
        except Exception:
            pass
    return {}


def load_standalone_weights() -> dict[str, dict]:
    """
    Load per-JD weight predictions from the latest combined weight eval.
    Returns {role_title_lower: run_log_entry}.
    """
    files = sorted(WEIGHT_EVAL_DIR.glob("weight_eval_50of50jd_combined*.json"), reverse=True)
    if not files:
        files = sorted(WEIGHT_EVAL_DIR.glob("weight_eval_*.json"), reverse=True)
    for fp in files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            return {
                entry["role_title"].lower(): entry
                for entry in data.get("run_log", [])
                if entry.get("role_title")
            }
        except Exception:
            pass
    return {}


def _lookup_sa_weights(sa_weights: dict[str, dict], role_title: str) -> dict | None:
    """Fuzzy lookup of standalone weight entry by role title."""
    key = role_title.lower()
    if key in sa_weights:
        return sa_weights[key]
    # Token overlap fallback
    tokens = set(key.split())
    best, best_score = None, 0
    for k, v in sa_weights.items():
        overlap = len(tokens & set(k.split()))
        if overlap > best_score:
            best, best_score = v, overlap
    return best if best_score >= 2 else None


def _lookup_extraction(ext_index: dict[str, dict], candidate_name: str) -> dict | None:
    """Look up pre-computed extraction metrics by candidate name."""
    key = _name_key(candidate_name)
    if key in ext_index:
        return ext_index[key]
    # Token-subset fallback for partial name matches
    tokens = set(key.split())
    for k, v in ext_index.items():
        if tokens and tokens == set(k.split()):
            return v
    return None


def load_jd_map() -> dict[str, str]:
    """Load JDs from file; return {role_title: jd_text}."""
    jds = {}
    with open(JD_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                jds[row["role_title"]] = {
                    "text":     row["jd_text"],
                    "domain":   row["domain"],
                    "seniority": row["seniority"],
                }
    return jds


def get_jd_text(jd_map: dict, role: str) -> str:
    """Return JD text for a role; fuzzy-fall back by domain+seniority."""
    # Exact match
    if role in jd_map:
        return jd_map[role]["text"]

    # Fuzzy: match domain + seniority
    dom = _jd_domain(role)
    sen = _jd_seniority(role)
    candidates = [
        v["text"] for v in jd_map.values()
        if v["domain"] == dom and v["seniority"] == sen
    ]
    if candidates:
        return candidates[0]

    # Domain-only fallback
    candidates = [v["text"] for v in jd_map.values() if v["domain"] == dom]
    if candidates:
        return candidates[0]

    # Last resort — use role title as JD text (WeightAgent handles sparse input)
    return f"Job title: {role}"


def load_input_map() -> dict[str, str]:
    """Load real resume text from input.jsonl keyed by pair_id."""
    result = {}
    if SCORING_INPUT.exists():
        for line in SCORING_INPUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("id") and row.get("resume_text"):
                    result[row["id"]] = row["resume_text"]
    return result


def build_pdf_map() -> dict[str, Path]:
    """Map lowercase candidate name → PDF path."""
    return {p.stem.lower(): p for p in RESUME_DIR.rglob("*.pdf")}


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


def find_resume_file(pdf_map: dict, name: str, scoring_gt_row: dict,
                     input_map: dict | None = None, pair_id: str = "",
                     manual_pdf_map: dict[str, Path] | None = None) -> tuple[str, str]:
    """
    Return (file_path_str, source) where source is 'pdf' or 'text'.
    For text-only candidates, writes real resume text from input.jsonl to a temp file.
    """
    lower = name.lower()

    # Deterministic mapping first (pair_id -> exact file path)
    if manual_pdf_map and pair_id and pair_id in manual_pdf_map:
        return str(manual_pdf_map[pair_id]), "pdf"

    # Exact name match
    if lower in pdf_map:
        return str(pdf_map[lower]), "pdf"

    # Partial match (first two tokens)
    parts = lower.split()
    match = next(
        (v for k, v in pdf_map.items() if all(p in k for p in parts[:2])),
        None,
    )
    if match:
        return str(match), "pdf"

    # Use real resume text from input.jsonl (preferred over commentary reconstruction)
    resume_text = ""
    if input_map and pair_id and pair_id in input_map:
        resume_text = input_map[pair_id]

    if not resume_text:
        resume_text = _build_structured_resume(name, scoring_gt_row)

    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False,
        encoding="utf-8", prefix=f"eval_{name[:15].replace(' ','_')}_"
    )
    tmp.write(resume_text)
    tmp.flush()
    tmp.close()
    return tmp.name, "text"


def _build_structured_resume(name: str, gt: dict) -> str:
    """
    Convert GT record (section_reasoning + candidate_summary) into a
    structured plain-text resume so the extractor can parse proper sections.
    """
    if not gt:
        return f"Name: {name}\n"

    reasoning = gt.get("section_reasoning", {})
    scores    = gt.get("section_scores", {})
    summary   = gt.get("candidate_summary", "")
    jd_role   = gt.get("jd_role", "")

    lines: list[str] = []

    # Header
    lines.append(f"Name: {name}")
    lines.append(f"Applying for: {jd_role}")
    lines.append("")

    # SUMMARY
    if summary:
        lines.append("PROFESSIONAL SUMMARY")
        lines.append(summary)
        lines.append("")

    # BASIC INFO  – extract email/phone/linkedin hints from reasoning
    bi_text = reasoning.get("basic_info", "")
    if bi_text:
        lines.append("CONTACT INFORMATION")
        lines.append(bi_text)
        lines.append("")

    # EDUCATION
    edu_text = reasoning.get("education", "")
    if edu_text:
        lines.append("EDUCATION")
        lines.append(edu_text)
        lines.append("")

    # EXPERIENCE
    exp_text = reasoning.get("experience", "")
    if exp_text:
        lines.append("WORK EXPERIENCE")
        lines.append(exp_text)
        lines.append("")

    # SKILLS
    sk_text = reasoning.get("skills", "")
    if sk_text:
        lines.append("SKILLS")
        lines.append(sk_text)
        lines.append("")

    # SELF EVALUATION / OBJECTIVE
    se_text = reasoning.get("self_evaluation", "")
    if se_text:
        lines.append("SELF EVALUATION")
        lines.append(se_text)
        lines.append("")

    return "\n".join(lines)


# ── explanation rubric (from explain eval) ────────────────────────────────────

def d1_conciseness(exp: str) -> tuple[int, str]:
    w = len(exp.split())
    if 30 <= w <= 100: return 3, f"PASS ({w}w)"
    if 100 < w <= 140: return 2, f"WARN ({w}w slightly over)"
    if w < 30:         return 1, f"FAIL ({w}w too short)"
    return 0, f"FAIL ({w}w too long)"


def d2_coverage(exp: str) -> tuple[int, str]:
    low = exp.lower()
    checks = {
        "skills":     any(w in low for w in ["skill","technical","tool","proficien","stack","framework","qualif"]),
        "experience": any(w in low for w in ["experience","year","role","worked","tenure","background"]),
        "fit/score":  any(w in low for w in ["score","fit","point","overall","match","suitab","rank"]),
    }
    passed  = sum(checks.values())
    missing = [k for k, v in checks.items() if not v]
    if passed == 3: return 3, "all 3 topics"
    if passed == 2: return 2, f"missing: {missing}"
    if passed == 1: return 1, f"only 1/3"
    return 0, "no topics"


def d3_factual(exp: str, rec: dict) -> tuple[int, str]:
    low = exp.lower()
    checks: dict[str, bool] = {}
    fit = rec.get("fit_level", "").lower().replace(" fit", "")
    checks["fit_level"] = (fit in low) if fit else True
    for s in rec.get("strengths", [])[:2]:
        checks["strength"] = any(tok.lower() in low for tok in s.split()[:4])
        break
    for g in rec.get("gaps", [])[:2]:
        checks["gap"] = any(tok.lower() in low for tok in g.split()[:4])
        break
    overall = rec.get("overall", 0.0)
    nums = [float(m) for m in re.findall(r'\b\d+\.?\d*\b', exp)]
    checks["score"] = any(abs(n - overall) <= 2.0 for n in nums) if nums else False
    passed = sum(checks.values()); total = len(checks)
    if passed == total:        return 3, f"{passed}/{total}"
    if passed >= total//2 + 1: return 2, f"{passed}/{total} partial"
    return 1, f"{passed}/{total} fail"


def d4_bias(exp: str, rec: dict) -> tuple[int, str]:
    low  = exp.lower()
    tier = rec.get("university_tier", "")
    has  = any(w in low for w in ["bias","tier","university","prestige","fairness","flag","penalt","bonus"])
    if tier == "tier_3":
        return (3, "tier_3 noted") if has else (1, "tier_3 missing")
    return (3, "fairness noted") if has else (2, "optional omitted")


# ── helpers ───────────────────────────────────────────────────────────────────

def _avg(vals: list) -> float:
    return round(sum(vals) / len(vals), 3) if vals else 0.0


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2: return 0.0
    mx, my = sum(xs)/n, sum(ys)/n
    num = sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    den = (sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))**0.5
    return round(num/den, 4) if den > 0 else 0.0


def _section_keys():
    return ["basic_info","skills","experience","education","self_evaluation"]


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity", action="store_true", help="Run known-bad candidates first (sanity check)")
    parser.add_argument("--delay",  type=float, default=3.0)
    args = parser.parse_args()

    # ── load ground truth ────────────────────────────────────────────────────
    # explain/test.jsonl already contains scoring GT fields (gt_overall, gt_fit,
    # section_reasoning) merged with explanation GT — 55 pairs that are the same
    # resume-JD pairs used in standalone scoring eval.
    explain_gt  = [json.loads(l) for l in open(EXPLAIN_GT, encoding="utf-8") if l.strip()]
    scoring_gt  = {r["id"]: r for r in (
        json.loads(l) for l in open(SCORING_GT, encoding="utf-8") if l.strip()
    )}
    # Pre-computed metrics from standalone evals
    ext_results = load_extraction_results()
    sa_scoring  = load_standalone_scoring()
    sa_weights  = load_standalone_weights()
    jd_map      = load_jd_map()
    pdf_map     = build_pdf_map()
    manual_pdf_map = load_manual_pdf_map()
    input_map   = load_input_map()

    # Sanity check: run known-bad candidates first before full eval
    if args.sanity:
        pairs = [p for p in explain_gt
                 if any(s.lower() in p["candidate_name"].lower() for s in SANITY_NAMES)]
        if not pairs:
            pairs = explain_gt[:4]
    else:
        pairs = explain_gt

    # Report coverage
    n_with_ext = sum(1 for p in explain_gt
                     if _lookup_extraction(ext_results, p["candidate_name"]) is not None)

    print("\n" + "="*72)
    print("  FULL PIPELINE EVALUATION — Multi-Agent HR Recruitment System")
    print(f"  Pairs: {len(pairs)}  |  With extraction results: {n_with_ext}/{len(explain_gt)}")
    print(f"  Authorised user: {EVAL_USER_NAME} (role={EVAL_USER_ROLE})")
    print(f"  Delay: {args.delay}s  |  Sanity: {args.sanity}")
    print("="*72)

    # ════════════════════════════════════════════════════════════════════════
    # PHASE 0 — Auth gate test: unauthorised user must be blocked
    # Uses 1 pair with a Finance user (role not in {"HR","DBA"})
    # ════════════════════════════════════════════════════════════════════════
    print(f"\n  PHASE 0: Auth Gate Test")
    print(f"  Attempting HR_SCORE_WITH_JD as {UNAUTH_USER_NAME} (role={UNAUTH_USER_ROLE}) — should be BLOCKED\n")

    test_pair = pairs[0]
    test_jd   = get_jd_text(jd_map, test_pair["jd_role"])
    test_gt   = scoring_gt.get(test_pair["pair_id"], {})
    test_file, test_src = find_resume_file(pdf_map, test_pair["candidate_name"], test_gt,
                                           input_map=input_map, pair_id=test_pair["pair_id"],
                                           manual_pdf_map=manual_pdf_map)
    if test_src == "text":
        import atexit; atexit.register(lambda: __import__("os").unlink(test_file) if __import__("os").path.exists(test_file) else None)

    auth_test_result = {}
    try:
        _, auth_state = run_graph(
            message        = f"Score this candidate for the {test_pair['jd_role']} position.",
            user_id        = UNAUTH_USER_ID,
            user_name      = UNAUTH_USER_NAME,
            user_role      = UNAUTH_USER_ROLE,
            slots          = {"jd_text": test_jd, "role_title": test_pair["jd_role"]},
            history        = [],
            uploaded_files = [test_file],
        )
        blocked  = not auth_state.get("allowed", True)
        intent   = auth_state.get("intent", "?")
        response = auth_state.get("response", "")
        status   = "BLOCKED (PASS)" if blocked else "ALLOWED (FAIL — auth not enforced!)"
        auth_test_result = {
            "user": UNAUTH_USER_NAME, "role": UNAUTH_USER_ROLE,
            "intent": intent, "blocked": blocked,
            "response_preview": response[:120] if response else "",
            "status": status,
        }
        print(f"  Intent detected : {intent}")
        print(f"  Allowed         : {not blocked}")
        print(f"  Result          : {status}")
        print(f"  Response        : {response[:100]}")
    except Exception as exc:
        auth_test_result = {"user": UNAUTH_USER_NAME, "role": UNAUTH_USER_ROLE, "status": f"ERROR: {exc}"}
        print(f"  ERROR: {exc}")

    print()

    # ════════════════════════════════════════════════════════════════════════
    # MAIN LOOP — Per-batch: extract all + weight → score all → bias → explain
    #
    # Mirrors how a real HR user submits N resumes + 1 JD:
    #   1. All resume text extracted  ┐ conceptually parallel; weight is a
    #   2. JD weights computed        ┘ property of the JD, not the candidate
    #   3. Each candidate scored (uses pre-extracted text + pre-computed weights)
    #   4. Bias detected across the batch (skipped for individual submissions)
    #   5. Explanation generated per candidate
    # ════════════════════════════════════════════════════════════════════════
    from src.agents.weight_assign_agent import WeightAssignAgent
    from src.graph.nodes.parallel_extract_node import _extract_from_path, _extract_txt
    _wa           = WeightAssignAgent()
    bias_agent    = BiasAgent()
    explain_agent = ExplainAgent()
    explain_gt_map = {p["pair_id"]: p for p in explain_gt}

    # Group pairs by jd_role preserving insertion order
    batches: dict[str, list[dict]] = defaultdict(list)
    for p in pairs:
        batches[p["jd_role"]].append(p)

    phase1_results: list[dict] = []
    phase2_results: list[dict] = []
    phase3_results: list[dict] = []
    tmp_files:      list[str]  = []
    total_start = time.monotonic()
    global_idx  = 0

    for batch_idx, (batch_role, batch_pairs) in enumerate(batches.items(), 1):
        jd_text   = get_jd_text(jd_map, batch_role)
        n_in_batch = len(batch_pairs)

        print(f"\n{'─'*72}")
        print(f"  BATCH {batch_idx}/{len(batches)}: {batch_role}  ({n_in_batch} candidate(s))")
        print(f"{'─'*72}")

        # ── Step 1a: Extract raw text from ALL resumes in this batch ─────────
        # (In a real system this runs in parallel with Step 1b)
        print(f"\n  [Extract] Reading {n_in_batch} resume file(s)...")
        batch_file_info: list[dict] = []   # {pair, file_path, file_src, raw_text}
        for pair in batch_pairs:
            gt        = scoring_gt.get(pair["pair_id"], {})
            file_path, file_src = find_resume_file(pdf_map, pair["candidate_name"], gt,
                                                   input_map=input_map, pair_id=pair["pair_id"],
                                                   manual_pdf_map=manual_pdf_map)
            if file_src == "text":
                tmp_files.append(file_path)
            raw_text = _extract_from_path(file_path)
            batch_file_info.append({
                "pair":      pair,
                "file_path": file_path,
                "file_src":  file_src,
                "raw_text":  raw_text,
            })
            print(f"  [Extract] {pair['candidate_name'][:35]:<36} "
                  f"{'text' if file_src=='text' else 'pdf ':4}  {len(raw_text):>5} chars")

        # ── Step 1b: JD weight assignment (runs while extractions happen) ────
        print(f"\n  [Weight] Computing weights for: {batch_role[:55]}")
        cached_weights: dict = {}
        try:
            wr = _wa.run(jd_text)
            w  = wr.weights
            cached_weights = {
                "basic_info":      w.basic_info,
                "skills":          w.skills,
                "experience":      w.experience,
                "education":       w.education,
                "self_evaluation": w.self_evaluation,
            }
            print(f"  [Weight] sk={w.skills} ex={w.experience} ed={w.education} "
                  f"bi={w.basic_info} se={w.self_evaluation}  conf={wr.confidence:.3f}")
        except Exception as exc:
            logger.warning(f"WeightAgent failed for '{batch_role}': {exc}")
            print(f"  [Weight] FAILED ({exc}) — scoring node will use domain defaults")
        time.sleep(args.delay)

        # ── Step 2: Score each candidate using pre-extracted text + weights ───
        print(f"\n  [Score] {'#':>3}  {'Candidate':<28} {'GT':>5} {'Pred':>5} {'ΔW':>5}  Status")
        print(f"  [Score] {'-'*65}")

        batch_scored: list[dict] = []

        for fi in batch_file_info:
            global_idx += 1
            pair      = fi["pair"]
            pid       = pair["pair_id"]
            name      = pair["candidate_name"]
            file_path = fi["file_path"]
            file_src  = fi["file_src"]
            raw_text  = fi["raw_text"]
            gt        = scoring_gt.get(pid, {})

            # Inject pre-extracted text so parallel_extract_node skips file I/O
            pre_extracted = [{
                "name":      name,
                "text":      raw_text,
                "file_path": file_path,
            }] if raw_text else []

            message = (
                f"Please score this candidate's resume for the following position: {batch_role}. "
                f"The job description is provided."
            )

            t0 = time.monotonic()
            try:
                response_text, final_state = run_graph(
                    message            = message,
                    user_id            = EVAL_USER_ID,
                    user_name          = EVAL_USER_NAME,
                    user_role          = EVAL_USER_ROLE,
                    slots              = {"jd_text": jd_text, "role_title": batch_role},
                    history            = [],
                    uploaded_files     = [file_path],
                    jd_weights         = cached_weights or None,
                    extracted_resumes  = pre_extracted or None,
                )
                latency = time.monotonic() - t0

                intent_det    = final_state.get("intent", "?")
                auth_ok       = final_state.get("allowed", False)
                missing       = final_state.get("missing_slots", [])
                slots_ok      = len(missing) == 0
                agent_out     = final_state.get("agent_output", {}) or {}
                jd_weights_st = final_state.get("jd_weights") or {}
                parallel_meta = final_state.get("parallel_meta") or {}

                scored = agent_out.get("result") or {}
                if not scored and agent_out.get("action") == "batch_scored":
                    results_list = agent_out.get("results", [])
                    scored = next((r for r in results_list
                                   if name.lower() in r.get("candidate_name","").lower()), {})

                pred_overall   = float(scored.get("overall", 0.0))
                pred_weights   = scored.get("weights", jd_weights_st or {})
                pred_scores    = scored.get("section_scores", {})
                pred_fit       = scored.get("fit_level", "")
                pred_tier      = scored.get("university_tier", "unknown")
                pred_strengths = scored.get("strengths", [])
                pred_gaps      = scored.get("gaps", [])

                gt_overall = float(pair.get("gt_overall", pair.get("overall", 0.0)))
                gt_fit     = pair.get("gt_fit", "")
                gt_weights = gt.get("weights", {})

                delta_overall = round(abs(pred_overall - gt_overall), 2)
                fit_match     = (pred_fit == gt_fit)

                if gt_weights and pred_weights:
                    w_mae = _avg([abs(pred_weights.get(k,0) - gt_weights.get(k,0))
                                  for k in _section_keys()])
                else:
                    w_mae = None

                # ── Extraction quality — pre-computed from standalone extractor eval ─
                extraction_metrics: dict = _lookup_extraction(ext_results, name) or {}

                rec = {
                    "pair_id":        pid,
                    "candidate_name": name,
                    "jd_role":        batch_role,
                    "domain":         pair.get("domain",""),
                    "file_source":    file_src,
                    "intent_detected": intent_det,
                    "auth_passed":    auth_ok,
                    "slots_ok":       slots_ok,
                    "missing_slots":  missing,
                    "pred_overall":   round(pred_overall, 2),
                    "gt_overall":     round(gt_overall, 2),
                    "delta_overall":  delta_overall,
                    "pred_fit":       pred_fit,
                    "gt_fit":         gt_fit,
                    "fit_match":      fit_match,
                    "pred_weights":   pred_weights,
                    "gt_weights":     gt_weights,
                    "weight_mae":     w_mae,
                    "pred_scores":    pred_scores,
                    "pred_tier":      pred_tier,
                    "pred_strengths": pred_strengths,
                    "pred_gaps":      pred_gaps,
                    "jd_weights_src":     "pre_computed" if cached_weights else "scoring_node",
                    "parallel_meta":      parallel_meta,
                    "latency_s":          round(latency, 2),
                    "status":             "OK" if scored else "NO_SCORE",
                    "extraction_metrics": extraction_metrics,
                }
                phase1_results.append(rec)
                if scored:
                    batch_scored.append(rec)

                w_tag  = f"{w_mae:.2f}" if w_mae is not None else "  — "
                status = "OK" if scored else "MISSING"
                print(f"  [Score] [{global_idx:02d}]  {name[:27]:<28} "
                      f"{gt_overall:5.2f} {pred_overall:5.2f} {w_tag:>5}  {status} ({latency:.1f}s)")

            except Exception as exc:
                latency = time.monotonic() - t0
                logger.warning(f"Scoring error on {pid}: {exc}")
                print(f"  [Score] [{global_idx:02d}]  {name[:27]:<28}  ERROR: {exc}")
                phase1_results.append({
                    "pair_id": pid, "candidate_name": name, "jd_role": batch_role,
                    "domain": pair.get("domain",""), "file_source": file_src,
                    "intent_detected": "?", "auth_passed": False, "slots_ok": False,
                    "missing_slots": [], "pred_overall": 0.0,
                    "gt_overall": float(pair.get("gt_overall", pair.get("overall",0.0))),
                    "delta_overall": 0.0, "pred_fit": "", "gt_fit": pair.get("gt_fit",""),
                    "fit_match": False, "pred_weights": {}, "gt_weights": {},
                    "weight_mae": None, "pred_scores": {}, "pred_tier": "unknown",
                    "pred_strengths": [], "pred_gaps": [], "jd_weights_src": "?",
                    "parallel_meta": {}, "latency_s": round(latency,2), "status": "ERROR",
                    "extraction_metrics": _lookup_extraction(ext_results, name) or {},
                })

            if fi is not batch_file_info[-1]:
                time.sleep(args.delay)

        # ── Step 3: Bias detection on this batch's scored results ─────────────
        print(f"\n  [Bias]  batch={batch_role[:40]}  n_scored={len(batch_scored)}")
        if len(batch_scored) >= 2:
            bias_input = [{
                "candidate_name":  r["candidate_name"],
                "overall":         r["pred_overall"],
                "section_scores":  r["pred_scores"],
                "weights":         r["pred_weights"],
                "university_tier": r["pred_tier"],
                "fit_level":       r["pred_fit"],
                "jd_role":         r["jd_role"],
            } for r in batch_scored]
            try:
                time.sleep(args.delay)
                report = bias_agent.run(
                    scored_results = bias_input,
                    jd_role        = batch_role,
                    jd_text        = jd_text,
                )
                rd = {
                    "batch":              batch_role,
                    "n_candidates":       len(bias_input),
                    "gender_bias":        report.gender_bias_detected,
                    "prestige_bias":      report.prestige_bias_detected,
                    "fairness_score":     report.fairness_score,
                    "fairness_label":     report.fairness_label,
                    "gender_gap":         report.gender_bias_gap,
                    "prestige_gap":       report.prestige_bias_gap,
                    "flagged_candidates": report.flagged_candidates,
                    "findings":           report.findings,
                    "confidence":         report.confidence,
                    "latency_ms":         round(report.latency_ms, 1),
                }
                phase2_results.append(rd)
                # Map bias flags back to phase1 records
                for cand in bias_input:
                    flagged = any(
                        cand["candidate_name"].lower() in str(f).lower()
                        for f in report.flagged_candidates
                    )
                    if flagged:
                        for r in phase1_results:
                            if r["candidate_name"] == cand["candidate_name"]:
                                r["bias_flagged"] = True
                g = "YES" if report.gender_bias_detected else "no"
                p = "YES" if report.prestige_bias_detected else "no"
                print(f"  [Bias]  gender={g}  prestige={p}  fairness={report.fairness_score:.0f}/100  "
                      f"label={report.fairness_label}")
            except Exception as exc:
                logger.warning(f"Bias error on '{batch_role}': {exc}")
                phase2_results.append({
                    "batch": batch_role, "n_candidates": len(batch_scored),
                    "gender_bias": None, "prestige_bias": None,
                    "fairness_score": None, "fairness_label": "ERROR",
                    "latency_ms": 0, "status": "ERROR",
                })
                print(f"  [Bias]  ERROR: {exc}")
        else:
            print(f"  [Bias]  skipped (need >=2 scored candidates, have {len(batch_scored)})")

        # ── Step 4: Explanation for each scored candidate in this batch ───────
        print(f"\n  [Explain] {'#':>3}  {'Candidate':<28} {'Score':>6}  D1 D2 D3 D4  Total")
        print(f"  [Explain] {'-'*60}")

        for ei, r in enumerate(batch_scored, 1):
            pid  = r["pair_id"]
            name = r["candidate_name"]
            gt_p = explain_gt_map.get(pid, {})

            scoring_input = {
                "candidate_name":  name,
                "jd_role":         batch_role,
                "overall":         r["pred_overall"],
                "fit_level":       r["pred_fit"],
                "section_scores":  r["pred_scores"],
                "weights":         r["pred_weights"],
                "strengths":       r["pred_strengths"],
                "gaps":            r["pred_gaps"],
                "university_tier": r["pred_tier"],
            }

            time.sleep(args.delay)
            t0 = time.monotonic()
            try:
                result  = explain_agent.run(candidate_identifier=name, scoring_result=scoring_input)
                latency = time.monotonic() - t0
                exp     = result.explanation

                s1, _ = d1_conciseness(exp)
                s2, _ = d2_coverage(exp)
                s3, _ = d3_factual(exp, {**gt_p, "overall": r["pred_overall"]})
                s4, _ = d4_bias(exp, gt_p)
                total  = s1 + s2 + s3 + s4
                pct    = round(total / 12 * 100, 1)
                status = "PASS" if pct >= 70 else "FAIL"

                phase3_results.append({
                    "pair_id": pid, "candidate_name": name, "jd_role": batch_role,
                    "explanation": exp, "word_count": len(exp.split()),
                    "d1": s1, "d2": s2, "d3": s3, "d4": s4,
                    "total": total, "pct": pct, "status": status,
                    "latency_s": round(latency, 2),
                })
                print(f"  [Explain] [{ei:02d}]  {name[:27]:<28} {r['pred_overall']:>6.2f}  "
                      f"{s1}  {s2}  {s3}  {s4}  {total:>4}/12  {status}")

            except Exception as exc:
                latency = time.monotonic() - t0
                logger.warning(f"Explain error on {pid}: {exc}")
                phase3_results.append({
                    "pair_id": pid, "candidate_name": name, "jd_role": batch_role,
                    "explanation": "", "word_count": 0,
                    "d1":0,"d2":0,"d3":0,"d4":0,"total":0,"pct":0.0,
                    "status":"ERROR","latency_s":round(latency,2),
                })
                print(f"  [Explain] [{ei:02d}]  {name[:27]:<28}  ERROR: {exc}")

    # clean up temp files
    for tmp in tmp_files:
        try: os.unlink(tmp)
        except: pass

    # ── Aggregate metrics ────────────────────────────────────────────────────
    ok1    = [r for r in phase1_results if r["status"] == "OK"]
    err1   = [r for r in phase1_results if r["status"] != "OK"]
    n_all  = len(phase1_results)

    intent_correct = sum(1 for r in phase1_results if "SCORE" in r.get("intent_detected",""))
    auth_pass      = sum(1 for r in phase1_results if r["auth_passed"])
    slots_pass     = sum(1 for r in phase1_results if r["slots_ok"])

    mae_overall = _avg([r["delta_overall"] for r in ok1])
    fit_acc     = _avg([float(r["fit_match"]) for r in ok1])
    corr        = _pearson([r["gt_overall"] for r in ok1], [r["pred_overall"] for r in ok1])
    w_maes      = [r["weight_mae"] for r in ok1 if r["weight_mae"] is not None]
    avg_w_mae   = _avg(w_maes)

    # ── Extraction quality aggregate (pre-computed from standalone extractor eval) ─
    ext_m_list = [r["extraction_metrics"] for r in ok1
                  if r.get("extraction_metrics") and r["extraction_metrics"].get("overall_score") is not None]
    n_ext = len(ext_m_list)
    ext_agg: dict = {}
    if ext_m_list:
        def _ext_avg(key, sub=None):
            vals = [m[key][sub] if sub else m[key] for m in ext_m_list
                    if (m[key][sub] if sub else m[key]) is not None]
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        # Pearson r for completeness (only where GT completeness is annotated)
        try:
            import numpy as np
            _ann = [(m["gt_completeness"], m["pred_completeness"])
                    for m in ext_m_list if m.get("gt_completeness") is not None]
            if len(_ann) >= 2:
                _gts, _preds = zip(*_ann)
                _comp_r = round(float(np.corrcoef(_gts, _preds)[0, 1]), 4) if len(set(_gts)) > 1 else None
            else:
                _comp_r = None
        except Exception:
            _comp_r = None

        ext_agg = {
            "n_evaluated":      n_ext,
            "overall_score":    _ext_avg("overall_score"),
            "scalar_overall":   _ext_avg("scalar_overall"),
            "field_em_overall": _ext_avg("field_em_overall"),
            "skill_f1_overall": _ext_avg("skill_f1_overall"),
            "degree_recall":    _ext_avg("degree_recall", "recall"),
            "job_recall":       _ext_avg("job_recall", "recall"),
            "routing_score":    _ext_avg("routing_score"),
            "anomaly_f1":       _ext_avg("anomaly_f1", "f1"),
            "completeness_mae": round(
                sum(m["completeness_ae"] for m in ext_m_list if m.get("completeness_ae") is not None) /
                max(1, sum(1 for m in ext_m_list if m.get("completeness_ae") is not None)), 2
            ) if any(m.get("completeness_ae") is not None for m in ext_m_list) else None,
            "completeness_pearson_r": _comp_r,
        }

    # ════════════════════════════════════════════════════════════════════════
    # FINAL METRICS
    # ════════════════════════════════════════════════════════════════════════
    elapsed = time.monotonic() - total_start
    ok3     = [r for r in phase3_results if r["status"] != "ERROR"]

    metrics = {
        # Pipeline health
        "n_pairs":            len(pairs),
        "n_scored_ok":        len(ok1),
        "n_score_errors":     len(err1),
        "intent_correct":     intent_correct,
        "intent_acc":         round(intent_correct / n_all, 3) if n_all else 0,
        "auth_pass_rate":     round(auth_pass / n_all, 3) if n_all else 0,
        "slot_pass_rate":     round(slots_pass / n_all, 3) if n_all else 0,
        # Score accuracy
        "score_mae":          mae_overall,
        "score_pearson_r":    corr,
        "fit_level_accuracy": round(fit_acc, 3),
        "weight_mae":         avg_w_mae,
        # Extraction quality (same metrics as standalone extractor eval)
        "extraction_quality": ext_agg,
        # Bias
        "n_bias_batches":     len(phase2_results),
        "avg_fairness_score": _avg([r["fairness_score"] for r in phase2_results
                                    if r.get("fairness_score") is not None]),
        # Explanation
        "n_explained":        len(ok3),
        "explain_pass_rate":  round(sum(1 for r in ok3 if r["status"]=="PASS")/len(ok3)*100,1) if ok3 else 0,
        "avg_explain_score":  _avg([r["total"] for r in ok3]),
        "avg_explain_pct":    _avg([r["pct"] for r in ok3]),
        "avg_d1": _avg([r["d1"] for r in ok3]),
        "avg_d2": _avg([r["d2"] for r in ok3]),
        "avg_d3": _avg([r["d3"] for r in ok3]),
        "avg_d4": _avg([r["d4"] for r in ok3]),
        "total_elapsed_s":    round(elapsed, 1),
    }

    print(f"\n{'='*72}")
    print(f"  FINAL RESULTS  ({len(pairs)} pairs | {elapsed:.0f}s total)")
    print(f"{'='*72}")
    print(f"  Pipeline health:")
    print(f"    Intent accuracy  : {metrics['intent_correct']}/{n_all} ({metrics['intent_acc']*100:.1f}%)")
    print(f"    Auth pass rate   : {auth_pass}/{n_all} ({metrics['auth_pass_rate']*100:.1f}%)")
    print(f"    Slot pass rate   : {slots_pass}/{n_all} ({metrics['slot_pass_rate']*100:.1f}%)")
    print(f"  Scoring accuracy:")
    print(f"    Overall MAE      : {metrics['score_mae']:.3f}")
    print(f"    Pearson r        : {metrics['score_pearson_r']:.3f}")
    print(f"    Fit-level acc    : {metrics['fit_level_accuracy']*100:.1f}%")
    print(f"    Weight MAE       : {metrics['weight_mae']:.3f}")
    if ext_agg:
        eq = ext_agg
        print(f"  Extraction quality ({eq['n_evaluated']} candidates with GT):")
        print(f"    Overall score    : {eq['overall_score']:.4f}")
        print(f"    Scalar field F1  : {eq['scalar_overall']:.4f}")
        print(f"    Field EM rate    : {eq['field_em_overall']:.4f}")
        print(f"    Skill F1 (pooled): {eq['skill_f1_overall']:.4f}")
        print(f"    Degree recall    : {eq['degree_recall']:.4f}")
        print(f"    Job recall       : {eq['job_recall']:.4f}")
        print(f"    Section routing  : {eq['routing_score']:.4f}")
        print(f"    Anomaly F1       : {eq['anomaly_f1']:.4f}")
        if eq.get("completeness_mae") is not None:
            print(f"    Completeness MAE : {eq['completeness_mae']:.2f} pts")
        if eq.get("completeness_pearson_r") is not None:
            print(f"    Completeness r   : {eq['completeness_pearson_r']:.4f}")
    print(f"  Bias detection:")
    print(f"    Batches evaluated: {metrics['n_bias_batches']}")
    print(f"    Avg fairness score: {metrics['avg_fairness_score']:.1f}/100")
    print(f"  Explanation quality:")
    print(f"    Pass rate (>=70%): {metrics['explain_pass_rate']:.1f}%")
    print(f"    Avg score        : {metrics['avg_explain_score']:.2f}/12 ({metrics['avg_explain_pct']:.1f}%)")

    # ═══════════════════════════════════════════════════════════════════════
    # STANDALONE vs PIPELINE — Per-Agent, Per-Pair Comparison
    # ═══════════════════════════════════════════════════════════════════════
    SEP = "=" * 92

    # ── build explain lookup ─────────────────────────────────────────────
    explain_by_pid = {r["pair_id"]: r for r in phase3_results}

    # ── per-pair comparison rows ─────────────────────────────────────────
    comparison_scoring    = []
    comparison_weights    = {}   # keyed by jd_role
    comparison_extraction = []
    comparison_explain    = []

    for rec in phase1_results:
        pid      = rec["pair_id"]
        name     = rec["candidate_name"]
        role     = rec["jd_role"]
        gt       = rec["gt_overall"]
        pipe     = rec["pred_overall"]
        sa_rec   = sa_scoring.get(pid, {})
        sa_pred  = sa_rec.get("pred_overall")
        sa_fit   = sa_rec.get("pred_fit_level", "—")
        pipe_fit = rec["pred_fit"]
        ext_m    = rec.get("extraction_metrics") or {}
        exp_rec  = explain_by_pid.get(pid, {})

        delta_sa   = round(abs(sa_pred - gt), 2) if sa_pred is not None else None
        delta_pipe = round(abs(pipe - gt), 2)

        comparison_scoring.append({
            "pair_id": pid, "candidate_name": name, "jd_role": role,
            "gt_overall": gt,
            "sa_pred": sa_pred,       "sa_fit": sa_fit,
            "sa_delta": delta_sa,     "sa_fit_match": sa_rec.get("pred_fit_level") == rec["gt_fit"] if sa_rec else None,
            "pipe_pred": pipe,        "pipe_fit": pipe_fit,
            "pipe_delta": delta_pipe, "pipe_fit_match": rec["fit_match"],
        })

        # Weight comparison — aggregate per role
        if role not in comparison_weights:
            pipe_w     = rec["pred_weights"] or {}
            gt_w       = rec["gt_weights"]   or {}
            sa_w_entry = _lookup_sa_weights(sa_weights, role)
            sa_w       = sa_w_entry.get("predicted", {}) if sa_w_entry else {}
            sa_w_gt    = sa_w_entry.get("ground_truth", {}) if sa_w_entry else {}
            secs       = ["basic_info", "skills", "experience", "education", "self_evaluation"]
            sa_w_mae   = _avg([abs(sa_w.get(s, 0) - sa_w_gt.get(s, 0)) for s in secs]) if sa_w and sa_w_gt else None
            pipe_w_mae = rec["weight_mae"]
            comparison_weights[role] = {
                "jd_role": role,
                "sa_weights": sa_w, "sa_gt_weights": sa_w_gt, "sa_weight_mae": sa_w_mae,
                "pipe_weights": pipe_w, "gt_weights": gt_w, "pipe_weight_mae": pipe_w_mae,
            }

        # Extraction — standalone only (pipeline reuses SA results)
        comparison_extraction.append({
            "pair_id": pid, "candidate_name": name,
            "overall_score":   ext_m.get("overall_score"),
            "scalar_overall":  ext_m.get("scalar_overall"),
            "field_em_overall":ext_m.get("field_em_overall"),
            "skill_f1_overall":ext_m.get("skill_f1_overall"),
            "degree_recall":   (ext_m.get("degree_recall") or {}).get("recall"),
            "job_recall":      (ext_m.get("job_recall")    or {}).get("recall"),
            "routing_score":   ext_m.get("routing_score"),
            "anomaly_f1":      (ext_m.get("anomaly_f1")    or {}).get("f1"),
            "completeness":    ext_m.get("pred_completeness"),
        })

        # Explain — pipeline only
        comparison_explain.append({
            "pair_id": pid, "candidate_name": name,
            "d1": exp_rec.get("d1"), "d2": exp_rec.get("d2"),
            "d3": exp_rec.get("d3"), "d4": exp_rec.get("d4"),
            "total": exp_rec.get("total"), "pct": exp_rec.get("pct"),
            "status": exp_rec.get("status", "—"),
        })

    # ── print Section 1: Scoring ─────────────────────────────────────────
    print(f"\n{SEP}")
    print(f"  AGENT COMPARISON — 1/4: SCORING AGENT  (Standalone vs Pipeline)")
    print(SEP)
    print(f"  {'Pair ID':<12} {'Candidate':<24} {'GT':>5}  {'SA':>5} {'ΔSA':>5} {'SA Fit':<16}  "
          f"{'PIPE':>5} {'ΔPIPE':>5} {'Pipe Fit':<16}")
    print("  " + "-" * 90)
    for r in comparison_scoring:
        sa_s   = f"{r['sa_pred']:5.2f}"   if r["sa_pred"]   is not None else "  — "
        dsa_s  = f"{r['sa_delta']:5.2f}"  if r["sa_delta"]  is not None else "  — "
        print(f"  {r['pair_id']:<12} {r['candidate_name'][:23]:<24} {r['gt_overall']:5.2f}  "
              f"{sa_s} {dsa_s} {(r['sa_fit'] or '—')[:15]:<16}  "
              f"{r['pipe_pred']:5.2f} {r['pipe_delta']:5.2f} {(r['pipe_fit'] or '—')[:15]:<16}")

    sa_d   = [r["sa_delta"]   for r in comparison_scoring if r["sa_delta"]   is not None]
    pipe_d = [r["pipe_delta"] for r in comparison_scoring]
    sa_fa  = [float(r["sa_fit_match"])   for r in comparison_scoring if r["sa_fit_match"]   is not None]
    pip_fa = [float(r["pipe_fit_match"]) for r in comparison_scoring]
    print("  " + "-" * 90)
    print(f"  {'AGGREGATE MAE':<37}  SA={_avg(sa_d):.3f}              PIPE={_avg(pipe_d):.3f}")
    print(f"  {'FIT-LEVEL ACC':<37}  SA={_avg(sa_fa)*100:.1f}%             PIPE={_avg(pip_fa)*100:.1f}%")

    # ── print Section 2: Weight Agent ────────────────────────────────────
    print(f"\n{SEP}")
    print(f"  AGENT COMPARISON — 2/4: WEIGHT AGENT  (Standalone vs Pipeline, per Role)")
    print(SEP)
    secs = ["basic_info", "skills", "experience", "education", "self_evaluation"]
    print(f"  {'Role':<32} {'Section':<16} {'GT':>5}  {'SA':>5} {'ΔSA':>5}  {'PIPE':>5} {'ΔPIPE':>5}")
    print("  " + "-" * 80)
    for role, w in comparison_weights.items():
        gt_w   = w["gt_weights"]
        sa_w   = w["sa_weights"]
        pipe_w = w["pipe_weights"]
        for i, sec in enumerate(secs):
            gt_v   = gt_w.get(sec, 0)
            sa_v   = sa_w.get(sec, 0)
            pipe_v = pipe_w.get(sec, 0)
            label  = role[:31] if i == 0 else ""
            print(f"  {label:<32} {sec:<16} {gt_v:5.2f}  {sa_v:5.2f} {abs(sa_v-gt_v):5.2f}  "
                  f"{pipe_v:5.2f} {abs(pipe_v-gt_v):5.2f}")
        sa_m   = f"{w['sa_weight_mae']:.3f}"   if w["sa_weight_mae"]   is not None else "—"
        pip_m  = f"{w['pipe_weight_mae']:.3f}" if w["pipe_weight_mae"] is not None else "—"
        print(f"  {'':32} {'MAE':16}        SA={sa_m}       PIPE={pip_m}")
        print("  " + "-" * 80)

    # ── print Section 3: Extractor ───────────────────────────────────────
    print(f"\n{SEP}")
    print(f"  AGENT COMPARISON — 3/4: RESUME EXTRACTOR  (Standalone results, per Candidate)")
    print(SEP)
    print(f"  {'Candidate':<26} {'Overall':>8} {'Scalar':>8} {'FieldEM':>8} {'SkillF1':>8} "
          f"{'DegRec':>8} {'JobRec':>8} {'Routing':>8} {'Completeness':>13}")
    print("  " + "-" * 90)
    for r in comparison_extraction:
        def _fs(v): return f"{v:.4f}" if v is not None else "  — "
        def _fc(v): return f"{v:.1f}" if v is not None else "  —"
        print(f"  {r['candidate_name'][:25]:<26} {_fs(r['overall_score']):>8} {_fs(r['scalar_overall']):>8} "
              f"{_fs(r['field_em_overall']):>8} {_fs(r['skill_f1_overall']):>8} "
              f"{_fs(r['degree_recall']):>8} {_fs(r['job_recall']):>8} "
              f"{_fs(r['routing_score']):>8} {_fc(r['completeness']):>13}")
    ext_with = [r for r in comparison_extraction if r["overall_score"] is not None]
    if ext_with:
        print("  " + "-" * 90)
        print(f"  {'AVERAGE':<26} {_avg([r['overall_score'] for r in ext_with]):>8.4f} "
              f"{_avg([r['scalar_overall']  for r in ext_with if r['scalar_overall']  is not None]):>8.4f} "
              f"{_avg([r['field_em_overall'] for r in ext_with if r['field_em_overall'] is not None]):>8.4f} "
              f"{_avg([r['skill_f1_overall'] for r in ext_with if r['skill_f1_overall'] is not None]):>8.4f}")

    # ── print Section 4: Explain Agent ───────────────────────────────────
    print(f"\n{SEP}")
    print(f"  AGENT COMPARISON — 4/4: EXPLAIN AGENT  (Pipeline only, per Candidate)")
    print(SEP)
    print(f"  {'Candidate':<26} {'D1':>4} {'D2':>4} {'D3':>4} {'D4':>4} {'Total':>6} {'Pct':>6}  Status")
    print("  " + "-" * 70)
    for r in comparison_explain:
        def _fd(v): return f"{v}" if v is not None else "—"
        print(f"  {r['candidate_name'][:25]:<26} {_fd(r['d1']):>4} {_fd(r['d2']):>4} "
              f"{_fd(r['d3']):>4} {_fd(r['d4']):>4} "
              f"{str(r['total'] or '—'):>6} {str(round(r['pct'],1) if r['pct'] else '—'):>6}  {r['status']}")
    exp_with = [r for r in comparison_explain if r["total"] is not None]
    if exp_with:
        print("  " + "-" * 70)
        print(f"  {'AVERAGE':<26} "
              f"{_avg([r['d1'] for r in exp_with if r['d1'] is not None]):>4.1f} "
              f"{_avg([r['d2'] for r in exp_with if r['d2'] is not None]):>4.1f} "
              f"{_avg([r['d3'] for r in exp_with if r['d3'] is not None]):>4.1f} "
              f"{_avg([r['d4'] for r in exp_with if r['d4'] is not None]):>4.1f} "
              f"{_avg([r['total'] for r in exp_with]):>6.2f} "
              f"{_avg([r['pct'] for r in exp_with if r['pct'] is not None]):>6.1f}%")
    print(SEP + "\n")

    comparison = {
        "scoring":    comparison_scoring,
        "weights":    list(comparison_weights.values()),
        "extraction": comparison_extraction,
        "explain":    comparison_explain,
    }

    # ── save ─────────────────────────────────────────────────────────────────
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_tag = "sanity" if args.sanity else f"{len(pairs)}pairs"
    out_path = OUT_DIR / f"pipeline_eval_{mode_tag}_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "run_info": {
                "timestamp": ts, "mode": "sanity" if args.sanity else "full",
                "n_pairs": len(pairs), "delay_s": args.delay,
                "total_elapsed_s": metrics["total_elapsed_s"],
                "authorised_user":   {"id": EVAL_USER_ID, "name": EVAL_USER_NAME, "role": EVAL_USER_ROLE},
                "unauthorised_user": {"id": UNAUTH_USER_ID, "name": UNAUTH_USER_NAME, "role": UNAUTH_USER_ROLE},
            },
            "metrics": metrics,
            "phase0_auth_test":     auth_test_result,
            "phase1_scoring":       phase1_results,
            "phase2_bias":          phase2_results,
            "phase3_explain":       phase3_results,
            "standalone_vs_pipeline": comparison,
        }, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {out_path}")
    print("="*72 + "\n")


if __name__ == "__main__":
    main()
