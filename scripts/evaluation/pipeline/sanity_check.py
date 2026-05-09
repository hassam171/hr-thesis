"""
Sanity Check — Pipeline Integration Test

Verifies the full agent pipeline after the extraction-outside-scoring refactor:

  Test 1  : Auth gate  — Finance user must be BLOCKED for HR_SCORE_WITH_JD
  Test 2  : Text resume — full pipeline: extract → weight → score → explain
            (compare explain with standalone ExplainAgent)
  Test 3  : PDF resume  — same full pipeline check
  Test 4  : Batch (2 PDFs, same JD) — adds bias agent check

What each test reports
----------------------
  Intent detection    — was HR_SCORE_WITH_JD correctly classified?
  Auth gate           — allowed / blocked with correct reason
  Extraction          — sections_json + completeness from parallel_extract_node
                        (confirms ResumeExtractorAgent now runs OUTSIDE scoring)
  Weights             — per-section weights from parallel_weight_node
  Scoring             — overall, section scores, fit level
  Bias                — fairness score + flags (batch only)
  Explanation         — pipeline explain vs standalone explain (D1–D4 rubric)

Usage:
    python scripts/evaluation/pipeline/sanity_check.py

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.graph.main_graph import run_graph
from src.agents.bias_agent import BiasAgent
from src.agents.explain_agent import ExplainAgent
from src.graph.nodes.parallel_extract_node import _extract_from_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── test fixtures ──────────────────────────────────────────────────────────────
TEXT_RESUME = ROOT / "data/datasets/resumes/ideal_generated/ideal_r001_finance_senior.txt"
PDF_RESUME_1 = next((ROOT / "data/datasets/resumes/Finance CVs/Assistant manager finance").glob("*.pdf"), None)
PDF_RESUME_2 = list((ROOT / "data/datasets/resumes/Finance CVs/Assistant manager finance").glob("*.pdf"))
PDF_RESUME_2 = PDF_RESUME_2[1] if len(PDF_RESUME_2) > 1 else None

JD_FILE = ROOT / "data/datasets/job_descriptions/all_jds.jsonl"

HR_USER    = dict(user_id=6,  user_name="Nadia Hussain", user_role="HR")
UNAUTH_USER = dict(user_id=8, user_name="Zara Khan",     user_role="Finance")

SECTION_KEYS = ["basic_info", "skills", "experience", "education", "self_evaluation"]

# ── helpers ────────────────────────────────────────────────────────────────────

def load_jd(domain: str = "finance", seniority: str = "senior") -> tuple[str, str]:
    """Return (role_title, jd_text) for the first matching JD."""
    with open(JD_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("domain") == domain and row.get("seniority") == seniority:
                    return row["role_title"], row["jd_text"]
    return "Senior Finance Manager", f"We are looking for an experienced Senior Finance Manager."


def sep(title: str = "", width: int = 70):
    if title:
        pad = max(0, width - len(title) - 4)
        print(f"\n{'─'*2} {title} {'─'*pad}")
    else:
        print("─" * width)


def ok_fail(cond: bool) -> str:
    return "✓  PASS" if cond else "✗  FAIL"


def rubric_d1(exp: str) -> tuple[int, str]:
    w = len(exp.split())
    if 30 <= w <= 100:  return 3, f"PASS ({w}w)"
    if 100 < w <= 140:  return 2, f"WARN ({w}w over)"
    if w < 30:          return 1, f"FAIL ({w}w short)"
    return 0, f"FAIL ({w}w long)"


def rubric_d2(exp: str) -> tuple[int, str]:
    low = exp.lower()
    hits = {
        "skills":     any(w in low for w in ["skill","technical","tool","proficien","stack"]),
        "experience": any(w in low for w in ["experience","year","role","worked","tenure"]),
        "fit/score":  any(w in low for w in ["score","fit","overall","match","point"]),
    }
    passed  = sum(hits.values())
    missing = [k for k, v in hits.items() if not v]
    if passed == 3: return 3, "all 3 topics"
    if passed == 2: return 2, f"missing: {missing}"
    return 1, f"only {passed}/3"


def rubric_d3(exp: str, rec: dict) -> tuple[int, str]:
    import re
    low  = exp.lower()
    fit  = rec.get("fit_level", "").lower().replace(" fit", "")
    nums = [float(m) for m in re.findall(r'\b\d+\.?\d*\b', exp)]
    ov   = rec.get("overall", 0.0)
    checks = {
        "fit_level": (fit in low) if fit else True,
        "score_ref": any(abs(n - ov) <= 2.0 for n in nums) if nums else False,
    }
    for s in rec.get("strengths", [])[:1]:
        checks["strength"] = any(t.lower() in low for t in s.split()[:4])
        break
    passed = sum(checks.values()); total = len(checks)
    if passed == total:           return 3, f"{passed}/{total}"
    if passed >= total // 2 + 1:  return 2, f"{passed}/{total} partial"
    return 1, f"{passed}/{total} fail"


def print_extraction(extracted_list: list | None):
    """Print section extraction results from parallel_extract_node output."""
    if not extracted_list:
        print("  [Extraction]  No extracted_resumes in final state")
        return
    for r in extracted_list:
        name         = r.get("name", "?")
        completeness = r.get("completeness", 0.0)
        sections_json = r.get("sections_json")
        if sections_json:
            try:
                sections = json.loads(sections_json)
                keys_found = [k for k in SECTION_KEYS if sections.get(k)]
                print(f"  [Extraction]  candidate={name}")
                print(f"                completeness={completeness:.0f}/100")
                print(f"                sections found={keys_found}")
                # Show brief contents
                bi = sections.get("basic_info", {})
                print(f"                basic_info.name={bi.get('name','?')}  email={'yes' if bi.get('email') else 'no'}")
                exp = sections.get("experience", {})
                jobs = exp.get("jobs", [])
                print(f"                experience.jobs={len(jobs)}")
                sk = sections.get("skills", {})
                tech = sk.get("technical", [])
                print(f"                skills.technical={tech[:5]}")
            except Exception as e:
                print(f"  [Extraction]  sections_json parse error: {e}")
        else:
            print(f"  [Extraction]  candidate={name}  sections_json=None (fallback to raw text)")


def print_weights(weights: dict):
    if not weights:
        print("  [Weights]  none in state")
        return
    wstr = "  ".join(f"{k[:2]}={v}" for k, v in weights.items())
    total = sum(weights.values())
    print(f"  [Weights]  {wstr}  total={total:.1f}")


def print_scoring(scored: dict, name: str):
    if not scored:
        print(f"  [Scoring]  NO SCORE for {name}")
        return
    ov  = scored.get("overall", 0.0)
    fit = scored.get("fit_level", "?")
    sec = scored.get("section_scores", {})
    src = scored.get("jd_match_source", "?")
    conf= scored.get("confidence_level", "?")
    print(f"  [Scoring]  {name}  overall={ov:.2f}/10  fit={fit}")
    print(f"             sections: " + "  ".join(f"{k[:2]}={v:.2f}" for k, v in sec.items()))
    print(f"             weight_src={src}  confidence={conf}")


def run_explain_standalone(scored: dict, jd_text: str) -> str:
    """Run ExplainAgent directly (standalone mode) for comparison."""
    try:
        agent = ExplainAgent()
        result = agent.run(
            candidate_identifier=scored.get("candidate_name", "candidate"),
            scoring_result=scored,
        )
        return result.explanation if hasattr(result, "explanation") else str(result)
    except Exception as e:
        return f"[standalone explain error: {e}]"


# ── test runner ────────────────────────────────────────────────────────────────

def run_single(
    label: str,
    file_path: str,
    jd_text: str,
    role_title: str,
    delay: float = 4.0,
) -> dict | None:
    """
    Run the full pipeline for one resume. Returns the scored dict or None.
    Prints: intent, auth, extraction, weights, scoring.
    """
    sep(label)
    raw_text = _extract_from_path(file_path)
    print(f"  File     : {Path(file_path).name}")
    print(f"  Raw text : {len(raw_text)} chars")

    pre_extracted = [{"name": Path(file_path).stem, "text": raw_text, "file_path": file_path}] if raw_text else []

    t0 = time.monotonic()
    try:
        response_text, final_state = run_graph(
            message           = f"Score this resume for the {role_title} position.",
            user_id           = HR_USER["user_id"],
            user_name         = HR_USER["user_name"],
            user_role         = HR_USER["user_role"],
            slots             = {"jd_text": jd_text, "role_title": role_title},
            history           = [],
            uploaded_files    = [file_path],
            extracted_resumes = pre_extracted or None,
        )
        latency = time.monotonic() - t0
    except Exception as exc:
        print(f"  ERROR: {exc}")
        return None

    intent  = final_state.get("intent", "?")
    allowed = final_state.get("allowed", False)
    missing = final_state.get("missing_slots", [])
    extr    = final_state.get("extracted_resumes") or []
    weights = final_state.get("jd_weights") or {}
    agent_out = final_state.get("agent_output") or {}
    pmeta   = final_state.get("parallel_meta") or {}

    # Pull scored dict
    scored = agent_out.get("result") or {}
    if not scored and agent_out.get("action") == "batch_scored":
        scored = (agent_out.get("results") or [{}])[0]

    print(f"\n  [Intent]    {intent}  {ok_fail(intent == 'HR_SCORE_WITH_JD')}")
    print(f"  [Auth]      allowed={allowed}  missing_slots={missing}  {ok_fail(allowed and not missing)}")
    print(f"  [ParallelMeta] {pmeta}")
    print()
    print_extraction(extr)
    print()
    print_weights(weights)
    print()
    name = scored.get("candidate_name") or Path(file_path).stem
    print_scoring(scored, name)
    print(f"\n  Latency: {latency:.1f}s")

    return scored


def test_auth_gate(jd_text: str, role_title: str, file_path: str):
    sep("TEST 1 — Auth Gate (Finance user → should be BLOCKED)")
    print(f"  User: {UNAUTH_USER['user_name']} (role={UNAUTH_USER['user_role']})")
    try:
        _, state = run_graph(
            message        = f"Score this resume for {role_title}.",
            user_id        = UNAUTH_USER["user_id"],
            user_name      = UNAUTH_USER["user_name"],
            user_role      = UNAUTH_USER["user_role"],
            slots          = {"jd_text": jd_text, "role_title": role_title},
            history        = [],
            uploaded_files = [file_path],
        )
        intent  = state.get("intent", "?")
        blocked = not state.get("allowed", True)
        resp    = (state.get("response") or "")[:120]
        print(f"  Intent  : {intent}")
        print(f"  Blocked : {blocked}  {ok_fail(blocked)}")
        print(f"  Response: {resp}")
    except Exception as exc:
        print(f"  ERROR: {exc}")


def test_explain(scored: dict, jd_text: str, label: str):
    sep(f"Explanation — {label}")
    if not scored:
        print("  No scored result — skipping explain")
        return

    name = scored.get("candidate_name", "?")
    delay = 4.0

    # Pipeline explain (via run_graph with HR_EXPLAIN_SCORE intent)
    # Pass scored_resumes so explain_node can find the candidate in session state.
    print(f"  [Explain via graph]")
    try:
        time.sleep(delay)
        _, es = run_graph(
            message        = f"Explain the score for {name}.",
            user_id        = HR_USER["user_id"],
            user_name      = HR_USER["user_name"],
            user_role      = HR_USER["user_role"],
            slots          = {"candidate_name_or_id": name, "jd_text": jd_text},
            history        = [],
            scored_resumes = [scored],
        )
        exp_graph = (es.get("response") or "")
    except Exception as exc:
        exp_graph = f"[graph explain error: {exc}]"

    # Standalone explain
    print(f"  [Explain standalone]")
    time.sleep(delay)
    exp_standalone = run_explain_standalone(scored, jd_text)

    for tag, exp in [("graph     ", exp_graph), ("standalone", exp_standalone)]:
        d1s, d1r = rubric_d1(exp)
        d2s, d2r = rubric_d2(exp)
        d3s, d3r = rubric_d3(exp, scored)
        total = d1s + d2s + d3s
        print(f"\n  {tag} explain:")
        print(f"    D1 conciseness : {d1s}/3  {d1r}")
        print(f"    D2 coverage    : {d2s}/3  {d2r}")
        print(f"    D3 factual     : {d3s}/3  {d3r}")
        print(f"    Total          : {total}/9")
        print(f"    Preview        : {exp[:150].replace(chr(10),' ')}")


def test_batch_bias(file1: str, file2: str, jd_text: str, role_title: str, delay: float = 4.0):
    sep("TEST 4 — Batch (2 PDFs) + Bias Agent")
    print(f"  PDF 1: {Path(file1).name}")
    print(f"  PDF 2: {Path(file2).name}")

    raw1 = _extract_from_path(file1)
    raw2 = _extract_from_path(file2)
    pre_extracted = [
        {"name": Path(file1).stem, "text": raw1, "file_path": file1},
        {"name": Path(file2).stem, "text": raw2, "file_path": file2},
    ]

    t0 = time.monotonic()
    try:
        _, final_state = run_graph(
            message           = f"Score these resumes for {role_title}.",
            user_id           = HR_USER["user_id"],
            user_name         = HR_USER["user_name"],
            user_role         = HR_USER["user_role"],
            slots             = {"jd_text": jd_text, "role_title": role_title},
            history           = [],
            uploaded_files    = [file1, file2],
            extracted_resumes = pre_extracted,
        )
        latency = time.monotonic() - t0
    except Exception as exc:
        print(f"  ERROR during batch scoring: {exc}")
        return

    agent_out = final_state.get("agent_output") or {}
    scored_list = agent_out.get("results", [])
    extr = final_state.get("extracted_resumes") or []
    weights = final_state.get("jd_weights") or {}

    print(f"\n  [Intent]  {final_state.get('intent','?')}  allowed={final_state.get('allowed',False)}")
    print()
    print_extraction(extr)
    print()
    print_weights(weights)

    print(f"\n  [Scoring] {len(scored_list)} result(s):")
    for r in scored_list:
        print(f"    {r.get('candidate_name','?'):<30} overall={r.get('overall',0):.2f}  fit={r.get('fit_level','?')}")

    # Bias
    if len(scored_list) >= 2:
        print(f"\n  [Bias]  Running BiasAgent on {len(scored_list)} candidates...")
        time.sleep(delay)
        try:
            report = BiasAgent().run(
                scored_results=[{
                    "candidate_name":  r["candidate_name"],
                    "overall":         r["overall"],
                    "section_scores":  r.get("section_scores", {}),
                    "weights":         r.get("weights", {}),
                    "university_tier": r.get("university_tier", "unknown"),
                    "fit_level":       r.get("fit_level", ""),
                    "jd_role":         r.get("jd_role", role_title),
                } for r in scored_list],
                jd_role=role_title,
                jd_text=jd_text,
            )
            print(f"  [Bias]  fairness={report.fairness_score:.0f}  label={report.fairness_label}")
            print(f"          gender_bias={report.gender_bias_detected}  prestige_bias={report.prestige_bias_detected}")
            print(f"          gender_gap={report.gender_bias_gap:.2f}  prestige_gap={report.prestige_bias_gap:.2f}")
            if report.flagged_candidates:
                print(f"          flagged={report.flagged_candidates}")
        except Exception as exc:
            print(f"  [Bias]  ERROR: {exc}")
    else:
        print(f"\n  [Bias]  Skipped — only {len(scored_list)} scored result(s)")

    print(f"\n  Latency: {latency:.1f}s")
    return scored_list


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*70)
    print("  PIPELINE SANITY CHECK — Extraction Outside Scoring Verification")
    print("="*70)

    if not TEXT_RESUME.exists():
        print(f"ERROR: text resume not found at {TEXT_RESUME}")
        return
    if not PDF_RESUME_1 or not PDF_RESUME_1.exists():
        print("ERROR: no PDF resumes found in Finance CVs/")
        return

    role_title, jd_text = load_jd(domain="finance", seniority="senior")
    print(f"\n  JD role : {role_title}")
    print(f"  JD text : {jd_text[:80]}...")

    # ── Test 1: Auth gate ──────────────────────────────────────────────────────
    test_auth_gate(jd_text, role_title, str(TEXT_RESUME))
    time.sleep(3)

    # ── Test 2: Text resume ────────────────────────────────────────────────────
    scored_text = run_single(
        label      = "TEST 2 — Text Resume (ideal_r001_finance_senior.txt)",
        file_path  = str(TEXT_RESUME),
        jd_text    = jd_text,
        role_title = role_title,
    )
    if scored_text:
        test_explain(scored_text, jd_text, "text resume")
    time.sleep(3)

    # ── Test 3: PDF resume ─────────────────────────────────────────────────────
    scored_pdf = run_single(
        label      = f"TEST 3 — PDF Resume ({PDF_RESUME_1.name})",
        file_path  = str(PDF_RESUME_1),
        jd_text    = jd_text,
        role_title = role_title,
    )
    if scored_pdf:
        test_explain(scored_pdf, jd_text, "pdf resume")
    time.sleep(3)

    # ── Test 4: Batch + Bias ───────────────────────────────────────────────────
    if PDF_RESUME_2:
        test_batch_bias(str(PDF_RESUME_1), str(PDF_RESUME_2), jd_text, role_title)
    else:
        print("\n  TEST 4 skipped — need at least 2 PDFs")

    sep()
    print("\n  SANITY CHECK COMPLETE")
    print("  Check the output above:")
    print("  1. Auth gate       — Finance user blocked?")
    print("  2. Text resume     — sections_json populated from parallel_extract_node?")
    print("  3. PDF resume      — sections_json populated?  weights from parallel_weight_node?")
    print("  4. Batch + Bias    — bias runs on batch, skipped for individuals?")
    print("  5. Explain         — pipeline explain vs standalone explain rubric scores close?")
    sep()


if __name__ == "__main__":
    main()
