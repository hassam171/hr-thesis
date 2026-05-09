"""
Explain Agent Evaluation -- Deterministic Rubric (No LLM Judge)

Evaluates ExplainAgent on 55 real scored pairs (predicted scores from the
scoring agent + expert metadata). Uses four deterministic dimensions.

Dimensions (0-3 each, max 12 per candidate):
  D1 Conciseness          -- word count within 30-100 word target
  D2 Coverage             -- required topics (skills, experience, fit/score) present
  D3 Factual Consistency  -- key facts from scoring result reflected correctly
  D4 Bias Transparency    -- bias/fairness note present when relevant

Usage:
    python scripts/evaluation/explain/evaluate_explain_agent.py
    python scripts/evaluation/explain/evaluate_explain_agent.py --sanity
    python scripts/evaluation/explain/evaluate_explain_agent.py --delay 4

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System -- Bahria University
"""

from __future__ import annotations

import argparse, json, re, sys, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.agents.explain_agent import ExplainAgent
from src.utils.logger import get_logger

logger = get_logger(__name__)

GT_FILE = ROOT / "data" / "ground_truth" / "explain" / "test.jsonl"
OUT_DIR = ROOT / "evaluations" / "explain" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def d1_conciseness(exp: str) -> tuple[int, str]:
    w = len(exp.split())
    if 30 <= w <= 100: return 3, f"PASS ({w}w in 30-100 range)"
    if 100 < w <= 140: return 2, f"WARN ({w}w slightly over 100)"
    if w < 30:         return 1, f"FAIL ({w}w below 30)"
    return 0, f"FAIL ({w}w well over target)"


def d2_coverage(exp: str) -> tuple[int, str]:
    low = exp.lower()
    checks = {
        "skills/tech": any(w in low for w in ["skill","technical","tool","proficien","stack","framework","qualif"]),
        "experience":  any(w in low for w in ["experience","year","role","worked","tenure","background"]),
        "fit/score":   any(w in low for w in ["score","fit","point","overall","match","suitab","rank"]),
    }
    passed  = sum(checks.values())
    missing = [k for k, v in checks.items() if not v]
    if passed == 3: return 3, "PASS -- all 3 topics covered"
    if passed == 2: return 2, f"PARTIAL -- missing: {missing}"
    if passed == 1: return 1, f"FAIL -- 1/3 covered, missing: {missing}"
    return 0, "FAIL -- no required topics"


def d3_factual_consistency(exp: str, rec: dict) -> tuple[int, str]:
    low = exp.lower()
    checks = {}

    fit = rec.get("fit_level", "").lower().replace(" fit", "")
    checks["fit_level"] = fit in low if fit else True

    strengths = rec.get("strengths", [])
    if strengths:
        checks["strength"] = any(
            any(tok.lower() in low for tok in s.split()[:4])
            for s in strengths[:2])

    gaps = rec.get("gaps", [])
    if gaps:
        checks["gap"] = any(
            any(tok.lower() in low for tok in g.split()[:4])
            for g in gaps[:2])

    overall = rec.get("overall", 0.0)
    nums = [float(m) for m in re.findall(r'\b\d+\.?\d*\b', exp)]
    checks["score_ballpark"] = any(abs(n - overall) <= 2.0 for n in nums) if nums else False

    passed = sum(checks.values()); total = len(checks)
    if passed == total:        return 3, f"PASS -- {passed}/{total}"
    if passed >= total//2 + 1: return 2, f"PARTIAL -- {passed}/{total}"
    return 1, f"FAIL -- {passed}/{total}"


def d4_bias_transparency(exp: str, rec: dict) -> tuple[int, str]:
    low  = exp.lower()
    tier = rec.get("university_tier", "")
    has  = any(w in low for w in ["bias","tier","university","prestige","fairness","flag","penalt","bonus"])
    if tier == "tier_3":
        return (3, "PASS -- tier_3 bias note present") if has else (1, "FAIL -- tier_3 note absent")
    if tier in ("tier_1", "tier_2"):
        return (3, "PASS -- proactive fairness note") if has else (2, "ACCEPTABLE -- optional note omitted")
    return (3, "PASS -- fairness note present") if has else (2, "ACCEPTABLE -- tier unknown")


def load_gt(sanity: bool) -> list[dict]:
    rows = []
    with open(GT_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line: rows.append(json.loads(line))
    return rows[:5] if sanity else rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--delay", type=float, default=3.0)
    args = parser.parse_args()

    records = load_gt(args.sanity)
    agent   = ExplainAgent()

    print("\n" + "="*70)
    print("  EXPLAIN AGENT EVALUATION")
    print(f"  Candidates : {len(records)}  |  Delay : {args.delay}s")
    print("="*70 + "\n")

    results = []; total_start = time.monotonic()

    for i, rec in enumerate(records, 1):
        pid  = rec["pair_id"]
        name = rec["candidate_name"]
        role = rec["jd_role"]
        ov   = rec["overall"]
        print(f"  [{i:02d}/{len(records)}] {name[:28]:<28} {role[:28]:<28} score={ov:.2f}", end="  ", flush=True)

        if i > 1: time.sleep(args.delay)

        scoring_input = {
            "candidate_name":  name, "jd_role": role,
            "overall":         ov,   "fit_level": rec["fit_level"],
            "section_scores":  rec["section_scores"],
            "weights":         rec["weights"],
            "strengths":       rec["strengths"],
            "gaps":            rec["gaps"],
            "university_tier": rec.get("university_tier", "unknown"),
        }

        t0 = time.monotonic()
        try:
            result  = agent.run(candidate_identifier=name, scoring_result=scoring_input)
            latency = time.monotonic() - t0
            exp     = result.explanation

            s1, r1 = d1_conciseness(exp)
            s2, r2 = d2_coverage(exp)
            s3, r3 = d3_factual_consistency(exp, rec)
            s4, r4 = d4_bias_transparency(exp, rec)
            total  = s1 + s2 + s3 + s4
            pct    = round(total / 12 * 100, 1)
            status = "PASS" if pct >= 70 else "FAIL"

            print(f"[{total}/12 {pct:.0f}%] {status}  {latency:.1f}s")

            results.append({
                "pair_id": pid, "candidate_name": name, "jd_role": role,
                "domain": rec.get("domain",""), "pred_overall": ov,
                "fit_level": rec["fit_level"], "university_tier": rec.get("university_tier",""),
                "explanation": exp, "word_count": len(exp.split()),
                "d1_conciseness": s1, "d2_coverage": s2,
                "d3_factual": s3, "d4_bias": s4,
                "total_score": total, "pct": pct, "status": status,
                "bias_flag_noted": result.bias_flag_noted, "peer_rank": result.peer_rank,
                "confidence": result.confidence, "latency_s": round(latency, 2),
                "reasons": {"d1": r1, "d2": r2, "d3": r3, "d4": r4},
            })

        except Exception as exc:
            latency = time.monotonic() - t0
            print(f"ERROR -- {exc}")
            logger.warning(f"ExplainAgent failed on {pid}: {exc}")
            results.append({
                "pair_id": pid, "candidate_name": name, "jd_role": role,
                "domain": rec.get("domain",""), "pred_overall": ov,
                "fit_level": rec["fit_level"], "university_tier": rec.get("university_tier",""),
                "explanation": "", "word_count": 0,
                "d1_conciseness":0,"d2_coverage":0,"d3_factual":0,"d4_bias":0,
                "total_score":0, "pct":0.0, "status":"ERROR",
                "bias_flag_noted":False, "peer_rank":"N/A", "confidence":0.0,
                "latency_s": round(latency,2), "reasons":{},
            })

    elapsed = time.monotonic() - total_start
    ok  = [r for r in results if r["status"] != "ERROR"]
    err = [r for r in results if r["status"] == "ERROR"]

    def avg(vals): return round(sum(vals)/len(vals), 3) if vals else 0.0

    metrics = {
        "n_evaluated":        len(ok),
        "n_errors":           len(err),
        "pass_rate_pct":      round(sum(1 for r in ok if r["status"]=="PASS")/len(ok)*100,1) if ok else 0,
        "avg_total_score":    avg([r["total_score"] for r in ok]),
        "avg_pct":            avg([r["pct"] for r in ok]),
        "avg_d1_conciseness": avg([r["d1_conciseness"] for r in ok]),
        "avg_d2_coverage":    avg([r["d2_coverage"] for r in ok]),
        "avg_d3_factual":     avg([r["d3_factual"] for r in ok]),
        "avg_d4_bias":        avg([r["d4_bias"] for r in ok]),
        "avg_word_count":     avg([r["word_count"] for r in ok]),
        "avg_latency_s":      avg([r["latency_s"] for r in ok]),
        "avg_confidence":     avg([r["confidence"] for r in ok]),
        "total_elapsed_s":    round(elapsed, 1),
    }

    print(f"\n{'='*70}")
    print(f"  RESULTS  ({len(ok)}/{len(results)} candidates in {elapsed:.0f}s)")
    print(f"{'='*70}")
    print(f"  Pass rate (>=70%):      {metrics['pass_rate_pct']}%")
    print(f"  Avg total:              {metrics['avg_total_score']}/12  ({metrics['avg_pct']}%)")
    print(f"  D1 Conciseness:         {metrics['avg_d1_conciseness']}/3")
    print(f"  D2 Coverage:            {metrics['avg_d2_coverage']}/3")
    print(f"  D3 Factual Consistency: {metrics['avg_d3_factual']}/3")
    print(f"  D4 Bias Transparency:   {metrics['avg_d4_bias']}/3")
    print(f"  Avg word count:         {metrics['avg_word_count']:.0f}w")
    print(f"  Avg latency:            {metrics['avg_latency_s']:.1f}s")

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_tag = "sanity" if args.sanity else f"{len(ok)}of{len(records)}"
    out_path = OUT_DIR / f"explain_eval_{mode_tag}_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "run_info": {
                "timestamp": ts, "mode": "sanity" if args.sanity else "full",
                "n_total": len(records), "n_ok": len(ok), "n_errors": len(err),
                "delay_s": args.delay, "total_elapsed_s": metrics["total_elapsed_s"],
                "gt_file": str(GT_FILE),
            },
            "metrics": metrics,
            "per_candidate": results,
        }, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {out_path}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
