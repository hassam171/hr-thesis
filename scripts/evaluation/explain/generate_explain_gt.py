"""
Generate Ground Truth for Explain Agent Evaluation

Merges the 55-pair few-shot scoring results (actual predicted scores from the
scoring agent) with test.jsonl metadata (candidate_name, jd_role, strengths,
gaps, section_reasoning, weights) to produce a single GT file that the explain
evaluator uses as input.

Why use predicted scores (not GT scores)?
  The ExplainAgent explains what the scoring agent actually produced.
  Evaluating it against GT scores would mix scoring error into explanation error.
  We use pred_* values so the explanation is judged on faithfully representing
  the real agent output.

Output:
    data/ground_truth/explain/test.jsonl   — 55 records

Usage:
    python scripts/evaluation/explain/generate_explain_gt.py

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

SCORING_RESULT = (ROOT / "evaluations" / "scoring" / "results" /
                  "scoring_eval_55pairs_few_shot_test_20260420_014829.json")
TEST_JSONL     = ROOT / "data" / "ground_truth" / "scoring" / "test.jsonl"
OUT_FILE       = ROOT / "data" / "ground_truth" / "explain" / "test.jsonl"
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)


def main():
    # Load 55 scored pairs
    with open(SCORING_RESULT, encoding="utf-8") as f:
        scored_pairs = json.load(f)["per_pair"]

    # Load test.jsonl keyed by id
    with open(TEST_JSONL, encoding="utf-8") as f:
        test_meta = {r["id"]: r for r in (json.loads(l) for l in f if l.strip())}

    records = []
    skipped = 0
    for pair in scored_pairs:
        pid  = pair["pair_id"]
        meta = test_meta.get(pid)
        if not meta:
            print(f"  WARNING: no meta for {pid}, skipping")
            skipped += 1
            continue
        if pair.get("error"):
            print(f"  WARNING: {pid} had scoring error, skipping")
            skipped += 1
            continue

        # Determine university tier from meta or pred
        tier = pair.get("pred_university_tier") or meta.get("university_tier") or "unknown"

        record = {
            "pair_id":          pid,
            "candidate_name":   meta["candidate_name"],
            "jd_role":          meta["jd_role"],
            "domain":           meta["domain"],
            # actual predicted scores — what ExplainAgent must faithfully explain
            "overall":          round(pair["pred_overall"], 2),
            "fit_level":        pair["pred_fit_level"],
            "section_scores":   pair["pred_section_scores"],
            "weights":          pair["pred_weights"],
            "university_tier":  tier,
            # narrative context from expert GT (strengths/gaps/reasoning)
            "strengths":        meta.get("strengths", []),
            "gaps":             meta.get("gaps", []),
            "section_reasoning": meta.get("section_reasoning", {}),
            # GT overall for reference (to check if prediction was close)
            "gt_overall":       pair["gt_overall"],
            "gt_fit":           pair["gt_fit"],
        }
        records.append(record)

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Written {len(records)} records to {OUT_FILE}")
    if skipped:
        print(f"Skipped {skipped} records (no meta or scoring error)")


if __name__ == "__main__":
    main()
