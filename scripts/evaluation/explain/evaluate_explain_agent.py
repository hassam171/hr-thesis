"""
Explain Agent Evaluation — Qualitative, No LLM Judge

Evaluates the ExplainAgent on a sample of scoring results using
purely deterministic checks. No secondary LLM calls needed.

Evaluation dimensions:
  1. Factual Consistency  — does the explanation reflect the actual scores?
  2. Coverage             — are required topics mentioned?
  3. Conciseness          — is it within the 30-80 word target?
  4. Bias Transparency    — does it mention bias when candidate was flagged?

Scoring: each dimension 0-3 points → max 12 per explanation.

Usage:
  python scripts/evaluation/explain/evaluate_explain_agent.py
  python scripts/evaluation/explain/evaluate_explain_agent.py --limit 5

Author: Hassam Kafeel
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.agents.explain_agent import ExplainAgent, ExplainResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

SCORING_GT = ROOT / "data/ground_truth/scoring/scoring_gt.jsonl"
OUT_DIR    = ROOT / "evaluations/explain"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ── dimension scorers (all deterministic) ────────────────────────────────────

def score_conciseness(explanation: str) -> tuple[int, str]:
    """0-3: word count within target range."""
    words = len(explanation.split())
    if 30 <= words <= 80:
        return 3, f"PASS ({words} words — within 30-80 target)"
    elif words < 30:
        return 1, f"FAIL ({words} words — below 30 minimum)"
    elif words <= 120:
        return 2, f"WARN ({words} words — slightly over 80)"
    else:
        return 0, f"FAIL ({words} words — well over 80)"


def score_coverage(explanation: str) -> tuple[int, str]:
    """0-3: required topics present."""
    exp_lower = explanation.lower()
    required = {
        "skills":     any(w in exp_lower for w in ["skill", "technical", "tool"]),
        "experience": any(w in exp_lower for w in ["experience", "year", "tenure"]),
        "fit/score":  any(w in exp_lower for w in ["score", "fit", "point", "overall"]),
    }
    passed = sum(required.values())
    missing = [k for k, v in required.items() if not v]
    if passed == 3:
        return 3, "PASS — all topics covered (skills, experience, fit/score)"
    elif passed == 2:
        return 2, f"PARTIAL — missing: {missing}"
    elif passed == 1:
        return 1, f"FAIL — only 1/3 topics covered, missing: {missing}"
    return 0, "FAIL — no required topics found"


def score_bias_transparency(
    explanation: str, bias_flag_noted: bool, university_tier: str
) -> tuple[int, str]:
    """0-3: bias/fairness mention present."""
    exp_lower = explanation.lower()
    mentions_bias = any(w in exp_lower for w in [
        "bias", "tier", "university", "fairness", "flag",
        "prestige", "bonus", "penalty",
    ])
    if mentions_bias:
        return 3, "PASS — bias/fairness transparency note present"
    elif bias_flag_noted:
        return 0, "FAIL — candidate was bias-flagged but explanation has no transparency note"
    elif university_tier == "tier_3":
        return 1, "WARN — tier_3 candidate: -0.05 penalty should be acknowledged"
    else:
        return 2, "ACCEPTABLE — no bias flag; mention not strictly required but preferred"


def score_factual_consistency(
    explanation: str, result: dict
) -> tuple[int, str]:
    """0-3: key facts from the scoring result reflected in explanation."""
    exp_lower = explanation.lower()
    checks = {}

    # Fit level mentioned
    fit = result.get("fit_level", "").lower()
    checks["fit_level"] = fit in exp_lower if fit else True

    # Strengths reflected
    strengths = result.get("strengths", [])
    if strengths:
        checks["strength_mentioned"] = any(
            any(word.lower() in exp_lower for word in s.split()[:3])
            for s in strengths[:2]
        )

    # Gaps reflected
    gaps = result.get("gaps", [])
    if gaps:
        checks["gap_mentioned"] = any(
            any(word.lower() in exp_lower for word in g.split()[:3])
            for g in gaps[:2]
        )

    passed = sum(checks.values())
    total  = len(checks)
    if passed == total:
        return 3, f"PASS — {passed}/{total} factual checks passed"
    elif passed >= total // 2:
        return 2, f"PARTIAL — {passed}/{total} factual checks passed"
    return 1, f"FAIL — only {passed}/{total} factual checks passed"


# ── load ground truth ─────────────────────────────────────────────────────────

def load_gt_pairs(limit: int) -> list[dict]:
    """Load scoring ground truth pairs for evaluation."""
    if not SCORING_GT.exists():
        print(f"Ground truth not found: {SCORING_GT}")
        print("Using synthetic test cases instead.")
        return _synthetic_cases()

    pairs = []
    with open(SCORING_GT, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    pairs = pairs[:limit]
    print(f"Loaded {len(pairs)} ground truth pairs from {SCORING_GT.name}")
    return pairs


def _synthetic_cases() -> list[dict]:
    """Minimal synthetic cases for smoke testing."""
    return [
        {
            "pair_id": "synth_001",
            "candidate_name": "Ahmed Raza",
            "jd_role": "Staff Accountant",
            "jd_domain": "finance",
            "overall": 5.8,
            "fit_level": "Moderate Fit",
            "section_scores": {
                "basic_info": 0.9, "skills": 2.1, "experience": 1.9,
                "education": 0.7, "self_evaluation": 0.2
            },
            "weights": {
                "basic_info": 1.0, "skills": 2.5, "experience": 4.5,
                "education": 1.5, "self_evaluation": 0.5
            },
            "strengths": ["3 years of direct accounting experience", "QuickBooks proficiency"],
            "gaps": ["Missing ACCA qualification", "No ERP system exposure"],
            "university_tier": "tier_1",
        },
        {
            "pair_id": "synth_002",
            "candidate_name": "Ayesha Khan",
            "jd_role": "Staff Accountant",
            "jd_domain": "finance",
            "overall": 4.2,
            "fit_level": "Weak Fit",
            "section_scores": {
                "basic_info": 0.8, "skills": 1.5, "experience": 1.4,
                "education": 0.4, "self_evaluation": 0.1
            },
            "weights": {
                "basic_info": 1.0, "skills": 2.5, "experience": 4.5,
                "education": 1.5, "self_evaluation": 0.5
            },
            "strengths": ["3 years of direct accounting experience", "QuickBooks proficiency"],
            "gaps": ["Missing ACCA qualification", "No ERP system exposure"],
            "university_tier": "tier_3",
        },
    ]


# ── main evaluation loop ──────────────────────────────────────────────────────

def evaluate(limit: int = 10) -> None:
    pairs = load_gt_pairs(limit)
    agent = ExplainAgent()

    results = []
    print(f"\n{'='*70}")
    print(f"Explain Agent Evaluation — {len(pairs)} candidates")
    print(f"{'='*70}\n")

    for i, pair in enumerate(pairs, 1):
        name    = pair.get("candidate_name", f"Candidate {i}")
        role    = pair.get("jd_role", "")
        overall = pair.get("overall", 0.0)

        print(f"[{i}/{len(pairs)}] {name} — {role} (score={overall:.1f})")

        # Build scoring result dict in the format ExplainAgent expects
        scoring_result = {
            "candidate_name":  name,
            "jd_role":         role,
            "overall":         overall,
            "fit_level":       pair.get("fit_level", ""),
            "section_scores":  pair.get("section_scores", {}),
            "weights":         pair.get("weights", {}),
            "strengths":       pair.get("strengths", []),
            "gaps":            pair.get("gaps", []),
            "university_tier": pair.get("university_tier", "unknown"),
        }

        t0 = time.monotonic()
        try:
            result = agent.run(
                candidate_identifier = name,
                scoring_result       = scoring_result,
                bias_report          = None,
                batch_results        = None,
            )
            latency = time.monotonic() - t0
        except Exception as exc:
            print(f"  ERROR: {exc}")
            results.append({
                "pair_id": pair.get("pair_id", f"pair_{i}"),
                "candidate": name,
                "error": str(exc),
                "total_score": 0,
                "max_score": 12,
            })
            continue

        explanation = result.explanation

        # ── score all four dimensions ─────────────────────────────────────
        s_conc,  r_conc  = score_conciseness(explanation)
        s_cov,   r_cov   = score_coverage(explanation)
        s_bias,  r_bias  = score_bias_transparency(
            explanation, result.bias_flag_noted,
            scoring_result.get("university_tier", "")
        )
        s_fact,  r_fact  = score_factual_consistency(explanation, scoring_result)

        total = s_conc + s_cov + s_bias + s_fact
        pct   = round(total / 12 * 100, 1)

        print(f"  Explanation: \"{explanation[:120]}{'...' if len(explanation) > 120 else ''}\"")
        print(f"  Conciseness:         {s_conc}/3  — {r_conc}")
        print(f"  Coverage:            {s_cov}/3  — {r_cov}")
        print(f"  Bias transparency:   {s_bias}/3  — {r_bias}")
        print(f"  Factual consistency: {s_fact}/3  — {r_fact}")
        print(f"  TOTAL: {total}/12  ({pct}%)  |  latency={latency:.1f}s  |  conf={result.confidence:.0%}\n")

        results.append({
            "pair_id":           pair.get("pair_id", f"pair_{i}"),
            "candidate":         name,
            "jd_role":           role,
            "overall_score":     overall,
            "fit_level":         pair.get("fit_level", ""),
            "university_tier":   scoring_result.get("university_tier", ""),
            "explanation":       explanation,
            "word_count":        len(explanation.split()),
            "conciseness":       s_conc,
            "coverage":          s_cov,
            "bias_transparency": s_bias,
            "factual_consistency": s_fact,
            "total_score":       total,
            "max_score":         12,
            "pct":               pct,
            "confidence":        result.confidence,
            "latency_s":         round(latency, 2),
            "bias_flag_noted":   result.bias_flag_noted,
            "peer_rank":         result.peer_rank,
            "reasons": {
                "conciseness":         r_conc,
                "coverage":            r_cov,
                "bias_transparency":   r_bias,
                "factual_consistency": r_fact,
            }
        })

    # ── aggregate summary ─────────────────────────────────────────────────
    print(f"{'='*70}")
    print("AGGREGATE RESULTS")
    print(f"{'='*70}")

    scored = [r for r in results if "error" not in r]
    if not scored:
        print("No successful evaluations.")
        return

    def _mean(vals): return round(sum(vals) / len(vals), 2) if vals else 0.0

    avg_total = _mean([r["total_score"] for r in scored])
    avg_pct   = _mean([r["pct"] for r in scored])
    avg_conc  = _mean([r["conciseness"] for r in scored])
    avg_cov   = _mean([r["coverage"] for r in scored])
    avg_bias  = _mean([r["bias_transparency"] for r in scored])
    avg_fact  = _mean([r["factual_consistency"] for r in scored])
    avg_words = _mean([r["word_count"] for r in scored])
    avg_lat   = _mean([r["latency_s"] for r in scored])
    avg_conf  = _mean([r["confidence"] for r in scored])

    pass_rate = round(sum(1 for r in scored if r["pct"] >= 70) / len(scored) * 100, 1)
    bias_transparency_rate = round(
        sum(1 for r in scored if r["bias_transparency"] >= 2) / len(scored) * 100, 1
    )

    print(f"  Candidates evaluated:  {len(scored)}")
    print(f"  Avg total score:       {avg_total}/12  ({avg_pct}%)")
    print(f"  Pass rate (>=70%):     {pass_rate}%")
    print(f"  Avg conciseness:       {avg_conc}/3")
    print(f"  Avg coverage:          {avg_cov}/3")
    print(f"  Avg bias transparency: {avg_bias}/3  (rate: {bias_transparency_rate}%)")
    print(f"  Avg factual consist.:  {avg_fact}/3")
    print(f"  Avg word count:        {avg_words:.0f} words")
    print(f"  Avg latency:           {avg_lat:.1f}s")
    print(f"  Avg confidence:        {avg_conf:.0%}")

    # ── save results ──────────────────────────────────────────────────────
    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = OUT_DIR / f"explain_eval_{len(scored)}pairs_{ts}.json"
    summary = {
        "timestamp":              ts,
        "n_evaluated":            len(scored),
        "n_errors":               len(results) - len(scored),
        "avg_total_score":        avg_total,
        "avg_pct":                avg_pct,
        "pass_rate_pct":          pass_rate,
        "avg_conciseness":        avg_conc,
        "avg_coverage":           avg_cov,
        "avg_bias_transparency":  avg_bias,
        "avg_factual_consistency": avg_fact,
        "bias_transparency_rate": bias_transparency_rate,
        "avg_word_count":         avg_words,
        "avg_latency_s":          avg_lat,
        "avg_confidence":         avg_conf,
        "pairs": results,
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Explain Agent")
    parser.add_argument("--limit", type=int, default=10,
                        help="Number of candidates to evaluate (default: 10)")
    args = parser.parse_args()
    evaluate(limit=args.limit)
