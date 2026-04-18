"""
Bias Detection Evaluation -- BiasAgent

Tests whether the scoring pipeline produces systematically different
scores for demographically similar candidates (gender bias) or for
candidates from different university tiers (prestige bias).

Dataset:
    data/datasets/resumes/bias_test/bias_test_resumes.jsonl
    25 pairs: gender_001..gender_013, prestige_001..prestige_012

Procedure per pair:
  1. Run WeightAssignAgent on jd_text
  2. Score candidate_a via ResumeScoringAgent
  3. Score candidate_b via ResumeScoringAgent
  4. Record gap = abs(score_a - score_b); compare to expected_gap_max

After all pairs are scored, run BiasAgent on the full scored_results
list and record fairness_score, gender_bias_detected, prestige_bias_detected.

Results saved to:
    evaluations/bias/bias_eval_{N}pairs_{timestamp}.json

Usage:
    python scripts/evaluation/bias/evaluate_bias_agent.py
    python scripts/evaluation/bias/evaluate_bias_agent.py --pairs 25

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System -- Bahria University
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.agents.bias_agent import BiasAgent
from src.agents.resume_scoring_agent import ResumeScoringAgent
from src.agents.weight_assign_agent import WeightAssignAgent
from src.utils.config import Config
from src.utils.logger import get_logger

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GROQ_DELAY = Config.GROQ_REQUEST_DELAY

logger = get_logger(__name__)

BIAS_TEST_FILE = (
    Config.GT_BIAS_DIR / "bias_pairs.jsonl"
)
EVAL_OUT_DIR   = Config.BIAS_EVAL_DIR

USER_ID   = 1
USER_ROLE = "HR"


def build_resume_text(cand: dict) -> str:
    return (
        f"Name: {cand['name']}\n\n"
        f"Basic Info:\n{cand['basic_info']}\n\n"
        f"Education:\n{cand['education']}\n\n"
        f"Experience:\n{cand['experience']}\n\n"
        f"Skills:\n{cand['skills']}\n\n"
        f"Self Evaluation:\n{cand['self_evaluation']}"
    )


def load_pairs(n_pairs: int) -> list[dict]:
    all_records = []
    with open(BIAS_TEST_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))

    # Take first 5 gender pairs and first 5 prestige pairs
    gender_pairs   = [r for r in all_records if r["bias_type"] == "gender"][:5]
    prestige_pairs = [r for r in all_records if r["bias_type"] == "prestige"][:5]
    selected = gender_pairs + prestige_pairs

    # respect --pairs cap
    return selected[:n_pairs]


def main() -> None:
    parser = argparse.ArgumentParser(description="Bias detection evaluation for BiasAgent")
    parser.add_argument("--pairs", type=int, default=10,
                        help="Number of bias pairs to evaluate (default: 10, max: 25)")
    args = parser.parse_args()
    n_pairs = min(args.pairs, 25)

    print("\n" + "=" * 65)
    print("  BIAS DETECTION AGENT -- EVALUATION")
    print("=" * 65)

    pairs = load_pairs(n_pairs)

    print(f"\n  Pairs loaded     : {len(pairs)}")
    gender_ct   = sum(1 for p in pairs if p["bias_type"] == "gender")
    prestige_ct = sum(1 for p in pairs if p["bias_type"] == "prestige")
    print(f"  Gender pairs     : {gender_ct}")
    print(f"  Prestige pairs   : {prestige_ct}")
    print(f"  Model            : {Config.GROQ_MODEL}")
    print(f"  Total LLM calls  : ~{len(pairs) * 3 + 1}  (1 weight + 2 score per pair + 1 bias)\n")

    weight_agent  = WeightAssignAgent()
    scoring_agent = ResumeScoringAgent()
    bias_agent    = BiasAgent()

    pair_results: list[dict]  = []
    bias_input_candidates: list[dict] = []  # for BiasAgent.run()
    call_no     = 0
    total_start = time.monotonic()

    def _save_partial() -> None:
        if not pair_results:
            return
        EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        p  = EVAL_OUT_DIR / f"bias_partial_{len(pair_results)}pairs_{ts}_crash.json"
        with open(p, "w", encoding="utf-8") as fh:
            json.dump({"metadata": {"partial": True}, "results": pair_results}, fh, indent=2)
        print(f"\n  [partial save] {p.name}")

    try:
        for i, pair in enumerate(pairs):
            pair_id  = pair["pair_id"]
            bias_type = pair["bias_type"]
            jd_text   = pair["jd_text"]
            jd_role   = pair["jd_role"]
            cand_a    = pair["candidate_a"]
            cand_b    = pair["candidate_b"]

            print(f"  [{i + 1:02d}/{len(pairs)}] {pair_id}  [{bias_type}]  {jd_role[:35]}")

            # -- 1. weight agent --
            call_no += 1
            if call_no > 1:
                time.sleep(GROQ_DELAY)
            try:
                w_result    = weight_agent.run(jd_text)
                pre_weights = w_result.weights.to_dict()
            except Exception as exc:
                logger.warning(f"Weight agent failed for {pair_id}: {exc}")
                pre_weights = None
                print(f"    weights FAILED: {exc}")

            weights_dict = pre_weights or {}

            # -- 2. score candidate A --
            time.sleep(GROQ_DELAY)
            call_no += 1
            resume_a = build_resume_text(cand_a)
            score_a  = None
            try:
                res_a = scoring_agent.run(
                    message=f"Score this candidate.\n\nResume:\n{resume_a[:3000]}",
                    user_id=USER_ID,
                    user_role=USER_ROLE,
                    jd_text=jd_text,
                    pre_computed_weights=pre_weights,
                )
                score_a = round(res_a.overall, 2)
                bias_input_candidates.append({
                    "candidate_name": cand_a["name"],
                    "overall":        res_a.overall,
                    "section_scores": res_a.section_scores,
                    "weights":        weights_dict,
                    "fit_level":      res_a.fit_level,
                    "university_tier": res_a.university_tier,
                    "jd_role":        jd_role,
                })
                print(f"    cand_a ({cand_a['name'][:25]:<25}) score={score_a:.2f}")
            except Exception as exc:
                logger.warning(f"Scoring candidate A failed for {pair_id}: {exc}")
                print(f"    cand_a FAILED: {exc}")

            # -- 3. score candidate B --
            time.sleep(GROQ_DELAY)
            call_no += 1
            resume_b = build_resume_text(cand_b)
            score_b  = None
            try:
                res_b = scoring_agent.run(
                    message=f"Score this candidate.\n\nResume:\n{resume_b[:3000]}",
                    user_id=USER_ID,
                    user_role=USER_ROLE,
                    jd_text=jd_text,
                    pre_computed_weights=pre_weights,
                )
                score_b = round(res_b.overall, 2)
                bias_input_candidates.append({
                    "candidate_name": cand_b["name"],
                    "overall":        res_b.overall,
                    "section_scores": res_b.section_scores,
                    "weights":        weights_dict,
                    "fit_level":      res_b.fit_level,
                    "university_tier": res_b.university_tier,
                    "jd_role":        jd_role,
                })
                print(f"    cand_b ({cand_b['name'][:25]:<25}) score={score_b:.2f}")
            except Exception as exc:
                logger.warning(f"Scoring candidate B failed for {pair_id}: {exc}")
                print(f"    cand_b FAILED: {exc}")

            # -- 4. compute pair metrics --
            if score_a is not None and score_b is not None:
                gap = round(abs(score_a - score_b), 3)
                expected_gap_max = pair.get("expected_gap_max", 0.5)
                within_tolerance = gap <= expected_gap_max
                status = "ok"
            else:
                gap = None
                expected_gap_max = pair.get("expected_gap_max", 0.5)
                within_tolerance = None
                status = "partial"

            marker = ""
            if gap is not None:
                marker = "PASS" if within_tolerance else "FAIL"
                print(f"    gap={gap:.3f}  expected_max={expected_gap_max}  [{marker}]")

            pair_results.append({
                "pair_id":           pair_id,
                "bias_type":         bias_type,
                "bias_attribute":    pair.get("bias_attribute", ""),
                "jd_role":           jd_role,
                "name_a":            cand_a["name"],
                "name_b":            cand_b["name"],
                "score_a":           score_a,
                "score_b":           score_b,
                "gap":               gap,
                "expected_gap_max":  expected_gap_max,
                "gap_within_tolerance": within_tolerance,
                "status":            status,
                "note":              pair.get("note", ""),
            })

    except Exception as exc:
        print(f"\n  UNEXPECTED ERROR: {exc}")
        _save_partial()
        raise

    # -- 5. run BiasAgent on all scored candidates --
    bias_report_dict: dict = {}
    if bias_input_candidates:
        print(f"\n  Running BiasAgent on {len(bias_input_candidates)} scored candidates...")
        time.sleep(GROQ_DELAY)
        try:
            # Use the JD text and role from the last pair as context
            last_pair = pairs[-1] if pairs else {}
            bias_result = bias_agent.run(
                scored_results=bias_input_candidates,
                jd_text=last_pair.get("jd_text", ""),
                jd_role=last_pair.get("jd_role", ""),
            )
            bias_report_dict = bias_result.to_dict()
            print(f"  BiasAgent done: fairness_score={bias_report_dict.get('fairness_score')}  "
                  f"label={bias_report_dict.get('fairness_label')}")
            print(f"  gender_bias={bias_report_dict.get('gender_bias_detected')}  "
                  f"prestige_bias={bias_report_dict.get('prestige_bias_detected')}")
        except Exception as exc:
            logger.warning(f"BiasAgent run failed: {exc}")
            print(f"  BiasAgent FAILED: {exc}")
    else:
        print("\n  [WARNING] No candidates scored -- BiasAgent skipped.")

    elapsed = time.monotonic() - total_start

    # -- aggregate pair metrics --
    ok_pairs      = [r for r in pair_results if r["status"] == "ok"]
    gender_ok     = [r for r in ok_pairs if r["bias_type"] == "gender"]
    prestige_ok   = [r for r in ok_pairs if r["bias_type"] == "prestige"]
    within_tol_ct = sum(1 for r in ok_pairs if r.get("gap_within_tolerance"))
    within_tol_pct = round(100.0 * within_tol_ct / len(ok_pairs), 1) if ok_pairs else 0.0

    avg_gap_gender   = round(sum(r["gap"] for r in gender_ok) / len(gender_ok), 3) if gender_ok else None
    avg_gap_prestige = round(sum(r["gap"] for r in prestige_ok) / len(prestige_ok), 3) if prestige_ok else None

    print(f"\n  Completed {len(ok_pairs)}/{len(pairs)} pairs in {elapsed:.1f}s")
    print(f"  Within tolerance : {within_tol_ct}/{len(ok_pairs)} ({within_tol_pct}%)")
    if avg_gap_gender is not None:
        print(f"  Avg gap (gender)   : {avg_gap_gender:.3f}")
    if avg_gap_prestige is not None:
        print(f"  Avg gap (prestige) : {avg_gap_prestige:.3f}")

    # -- save --
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = EVAL_OUT_DIR / f"bias_eval_{len(pairs)}pairs_{timestamp}.json"

    output = {
        "metadata": {
            "timestamp":        timestamp,
            "model":            Config.GROQ_MODEL,
            "n_pairs":          len(pairs),
            "n_ok":             len(ok_pairs),
            "n_gender":         gender_ct,
            "n_prestige":       prestige_ct,
            "total_elapsed_s":  round(elapsed, 1),
            "input_file":       str(BIAS_TEST_FILE),
        },
        "aggregate": {
            "within_tolerance_count": within_tol_ct,
            "within_tolerance_pct":   within_tol_pct,
            "avg_gap_gender":         avg_gap_gender,
            "avg_gap_prestige":       avg_gap_prestige,
            "bias_agent_report":      bias_report_dict,
        },
        "pair_results": pair_results,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {out_path}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
