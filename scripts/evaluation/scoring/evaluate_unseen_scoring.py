"""
Unseen Resume Evaluation -- Resume Scoring Agent

Scores resumes that were NOT used during calibration or training.
Ground truth annotations are optional; if provided, MAE is computed
against predicted overall scores.

Input file:
    data/ground_truth/scoring/unseen_scoring_samples/unseen_resumes.jsonl

Each record format:
    {
        "unseen_id":             "unseen_s01",
        "candidate_name":        "...",
        "jd_role":               "...",
        "jd_domain":             "...",
        "jd_text":               "...",
        "resume_text":           "...",
        "ground_truth_overall":  null,   // fill in after human annotation
        "ground_truth_scores":   null,   // optional per-section GT
        "annotator_notes":       ""
    }

If the file does not exist, a blank template with 3 sample records is
created so the user knows the format to fill in.

Usage:
    python scripts/evaluation/scoring/evaluate_unseen_scoring.py
    python scripts/evaluation/scoring/evaluate_unseen_scoring.py --annotate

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

from src.agents.resume_scoring_agent import ResumeScoringAgent
from src.agents.weight_assign_agent import WeightAssignAgent
from src.utils.config import Config
from src.utils.logger import get_logger

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GROQ_DELAY = Config.GROQ_REQUEST_DELAY

logger = get_logger(__name__)

UNSEEN_DIR  = Config.BASE_DIR / "data" / "ground_truth" / "scoring" / "unseen_scoring_samples"
UNSEEN_FILE = UNSEEN_DIR / "unseen_resumes.jsonl"
EVAL_OUT_DIR = Config.SCORING_EVAL_DIR

USER_ID   = 1
USER_ROLE = "HR"

TEMPLATE_RECORDS = [
    {
        "unseen_id":            "unseen_s01",
        "candidate_name":       "FILL_IN_NAME",
        "jd_role":              "FILL_IN_ROLE",
        "jd_domain":            "FILL_IN_DOMAIN",
        "jd_text":              "FILL_IN_JD_TEXT",
        "resume_text":          "FILL_IN_RESUME_TEXT",
        "ground_truth_overall": None,
        "ground_truth_scores":  None,
        "annotator_notes":      "",
    },
    {
        "unseen_id":            "unseen_s02",
        "candidate_name":       "FILL_IN_NAME",
        "jd_role":              "FILL_IN_ROLE",
        "jd_domain":            "FILL_IN_DOMAIN",
        "jd_text":              "FILL_IN_JD_TEXT",
        "resume_text":          "FILL_IN_RESUME_TEXT",
        "ground_truth_overall": None,
        "ground_truth_scores":  None,
        "annotator_notes":      "",
    },
    {
        "unseen_id":            "unseen_s03",
        "candidate_name":       "FILL_IN_NAME",
        "jd_role":              "FILL_IN_ROLE",
        "jd_domain":            "FILL_IN_DOMAIN",
        "jd_text":              "FILL_IN_JD_TEXT",
        "resume_text":          "FILL_IN_RESUME_TEXT",
        "ground_truth_overall": None,
        "ground_truth_scores":  None,
        "annotator_notes":      "",
    },
]


def print_annotation_template() -> None:
    print("\n" + "=" * 65)
    print("  ANNOTATION TEMPLATE")
    print("=" * 65)
    print("""
Each record in unseen_resumes.jsonl must follow this structure:

{
    "unseen_id":            "unseen_s01",         // unique ID
    "candidate_name":       "Ahmed Ali",           // candidate full name
    "jd_role":              "Senior Python Dev",   // job title
    "jd_domain":            "python",              // domain tag
    "jd_text":              "We are looking ...", // full JD text
    "resume_text":          "Name: Ahmed Ali ...", // full resume text
    "ground_truth_overall": 7.5,                  // human-rated 0-10, or null
    "ground_truth_scores":  {                     // optional per-section, or null
        "basic_info":       0.8,
        "skills":           3.0,
        "experience":       2.5,
        "education":        1.0,
        "self_evaluation":  0.7
    },
    "annotator_notes":      "Strong Python, weak management exp."
}

Steps:
  1. Fill in jd_text and resume_text for each unseen candidate.
  2. Run this script WITHOUT --annotate to get agent predictions.
  3. Review agent output, add your ground_truth_overall rating.
  4. Re-run WITHOUT --annotate to compute MAE against your ratings.
""")
    print("=" * 65 + "\n")


def load_unseen_records() -> list[dict]:
    records = []
    with open(UNSEEN_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def create_template_file() -> None:
    UNSEEN_DIR.mkdir(parents=True, exist_ok=True)
    with open(UNSEEN_FILE, "w", encoding="utf-8") as f:
        for rec in TEMPLATE_RECORDS:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  Template file created: {UNSEEN_FILE}")
    print("  Fill in the jd_text and resume_text fields, then re-run.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unseen resume evaluation for ResumeScoringAgent")
    parser.add_argument(
        "--annotate", action="store_true",
        help="Print annotation guide showing how to fill in ground truth",
    )
    args = parser.parse_args()

    if args.annotate:
        print_annotation_template()
        return

    print("\n" + "=" * 65)
    print("  RESUME SCORING AGENT -- UNSEEN RESUME EVALUATION")
    print("=" * 65)

    # -- handle missing file --
    if not UNSEEN_FILE.exists():
        print(f"\n  [INFO] Unseen resumes file not found:")
        print(f"         {UNSEEN_FILE}")
        print(f"\n  Creating blank template file with 3 sample records...")
        create_template_file()
        print(f"\n  Run with --annotate for the annotation guide.")
        print("=" * 65 + "\n")
        return

    try:
        records = load_unseen_records()
    except FileNotFoundError:
        print(f"\n  [ERROR] Could not read {UNSEEN_FILE}")
        print(f"  Run with --annotate for setup instructions.")
        sys.exit(1)

    if not records:
        print(f"\n  [ERROR] No records found in {UNSEEN_FILE}")
        print(f"  Fill in the template records and re-run.")
        sys.exit(1)

    # filter out unfilled templates
    real_records = [
        r for r in records
        if r.get("jd_text", "").upper() != "FILL_IN_JD_TEXT"
        and r.get("resume_text", "").upper() != "FILL_IN_RESUME_TEXT"
    ]

    if not real_records:
        print(f"\n  [WARNING] All {len(records)} record(s) still contain template placeholder text.")
        print(f"  Please fill in jd_text and resume_text fields in: {UNSEEN_FILE}")
        print("=" * 65 + "\n")
        return

    print(f"\n  Records found    : {len(records)}")
    print(f"  Records to score : {len(real_records)}  (skipping unfilled templates)")
    print(f"  Model            : {Config.GROQ_MODEL}\n")

    weight_agent  = WeightAssignAgent()
    scoring_agent = ResumeScoringAgent()
    eval_results  = []
    call_no       = 0
    total_start   = time.monotonic()

    def _save_partial() -> None:
        if not eval_results:
            return
        EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        p  = EVAL_OUT_DIR / f"unseen_partial_{len(eval_results)}records_{ts}_crash.json"
        with open(p, "w", encoding="utf-8") as fh:
            json.dump({"metadata": {"partial": True}, "results": eval_results}, fh, indent=2)
        print(f"\n  [partial save] {p.name}")

    try:
        for i, rec in enumerate(real_records):
            unseen_id  = rec["unseen_id"]
            jd_text    = rec["jd_text"]
            resume_text = rec["resume_text"]
            gt_overall = rec.get("ground_truth_overall")

            print(f"  [{i + 1:02d}/{len(real_records)}] {unseen_id}  {rec.get('jd_role','')[:40]}", end="", flush=True)

            # -- weight agent first --
            call_no += 1
            if call_no > 1:
                time.sleep(GROQ_DELAY)
            try:
                weight_result = weight_agent.run(jd_text)
                pre_weights   = weight_result.weights.to_dict()
            except Exception as exc:
                logger.warning(f"Weight agent failed for {unseen_id}: {exc}")
                pre_weights = None

            # -- score the resume --
            time.sleep(GROQ_DELAY)
            call_no += 1
            message = f"Score this candidate.\n\nResume:\n{resume_text[:3000]}"
            try:
                score_result = scoring_agent.run(
                    message=message,
                    user_id=USER_ID,
                    user_role=USER_ROLE,
                    jd_text=jd_text,
                    pre_computed_weights=pre_weights,
                )
                predicted_overall = round(score_result.overall, 2)

                mae = None
                if gt_overall is not None:
                    mae = round(abs(predicted_overall - float(gt_overall)), 3)

                print(f"  predicted={predicted_overall:.2f}  gt={gt_overall if gt_overall is not None else 'N/A'}  mae={mae if mae is not None else 'N/A'}")

                eval_results.append({
                    "unseen_id":          unseen_id,
                    "candidate_name":     rec.get("candidate_name", ""),
                    "jd_role":            rec.get("jd_role", ""),
                    "jd_domain":          rec.get("jd_domain", ""),
                    "status":             "ok",
                    "predicted_overall":  predicted_overall,
                    "fit_level":          score_result.fit_level,
                    "section_scores":     score_result.section_scores,
                    "weights":            score_result.weights,
                    "ground_truth_overall": gt_overall,
                    "mae":                mae,
                    "annotator_notes":    rec.get("annotator_notes", ""),
                    "confidence":         round(score_result.confidence, 4),
                    "confidence_level":   score_result.confidence_level,
                    "few_shot_used":      score_result.few_shot_used,
                    "latency_ms":         round(score_result.latency_ms, 1),
                })

            except Exception as exc:
                logger.warning(f"Scoring failed for {unseen_id}: {exc}")
                print(f"  FAILED -- {exc}")
                eval_results.append({
                    "unseen_id": unseen_id,
                    "status":    "failed",
                    "error":     str(exc),
                })

    except Exception as exc:
        print(f"\n  UNEXPECTED ERROR: {exc}")
        _save_partial()
        raise

    elapsed    = time.monotonic() - total_start
    ok_results = [r for r in eval_results if r["status"] == "ok"]

    # -- aggregate --
    mae_results = [r for r in ok_results if r.get("mae") is not None]
    avg_mae     = round(sum(r["mae"] for r in mae_results) / len(mae_results), 3) if mae_results else None

    print(f"\n  Scored {len(ok_results)}/{len(real_records)} in {elapsed:.1f}s")
    if avg_mae is not None:
        print(f"  MAE vs ground truth: {avg_mae:.3f}  (over {len(mae_results)} annotated records)")
    else:
        print(f"  MAE: N/A  (no ground_truth_overall values filled in yet)")

    # -- save --
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = EVAL_OUT_DIR / f"unseen_scoring_eval_{timestamp}.json"

    output = {
        "metadata": {
            "timestamp":        timestamp,
            "model":            Config.GROQ_MODEL,
            "n_records":        len(real_records),
            "n_scored":         len(ok_results),
            "n_annotated":      len(mae_results),
            "total_elapsed_s":  round(elapsed, 1),
            "input_file":       str(UNSEEN_FILE),
        },
        "aggregate": {
            "avg_mae":          avg_mae,
            "mae_over_n":       len(mae_results),
        },
        "results": eval_results,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {out_path}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
