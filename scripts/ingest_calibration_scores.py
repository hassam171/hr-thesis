"""
ingest_calibration_scores.py

Reads Claude-scored calibration JSONL and ingests each record into
ChromaDB scoring_examples collection.

Usage:
    python scripts/ingest_calibration_scores.py \
        --input data/calibration/scoring_calibration_output.jsonl

Each record in the output JSONL must have:
    id, candidate_name, candidate_summary, jd_role, domain,
    weights, section_reasoning, section_scores, overall,
    fit_level, strengths, gaps

The JD text is not in the output JSONL — it is looked up from the input JSONL
by matching id, so both files must be available.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.vector_store.chroma_manager import ChromaManager

INPUT_JSONL  = ROOT / "data" / "ground_truth" / "scoring" / "scoring_calibration_input.jsonl"
DEFAULT_OUT  = ROOT / "data" / "ground_truth" / "scoring" / "scoring_calibration_output.jsonl"
COLLECTION   = "scoring_examples"


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main(output_path: Path, input_source: Path = INPUT_JSONL) -> None:
    # Load input (to get jd_text by id)
    inputs = {r["id"]: r for r in load_jsonl(input_source)}

    # Load scored output from Claude
    outputs = load_jsonl(output_path)

    chroma = ChromaManager()
    ok = 0
    errors = 0

    for rec in outputs:
        rid = rec.get("id", "unknown")
        inp = inputs.get(rid)
        if not inp:
            print(f"[SKIP] id={rid} not found in input JSONL")
            errors += 1
            continue

        jd_text = inp.get("jd_text", "")

        # Validate scores
        weights       = rec.get("weights", {})
        section_scores = rec.get("section_scores", {})
        overall       = rec.get("overall", 0.0)

        required_keys = {"basic_info", "skills", "experience", "education", "self_evaluation"}
        if not required_keys.issubset(section_scores.keys()):
            print(f"[ERROR] id={rid} missing section scores — skipping")
            errors += 1
            continue

        for section, score in section_scores.items():
            max_w = weights.get(section, 5.0)
            if score > max_w + 0.05:
                print(f"[WARN] id={rid} section={section} score={score} exceeds weight={max_w} — clamping")
                section_scores[section] = max_w

        computed_overall = round(sum(section_scores.values()), 2)
        if abs(computed_overall - overall) > 0.1:
            print(f"[WARN] id={rid} overall mismatch: stated={overall} computed={computed_overall} — using computed")
            overall = computed_overall

        # Build the document text — JD text is the embedding key (same as live system)
        # Prepend candidate summary so retrieval also captures candidate profile similarity
        doc_text = (
            f"JD: {jd_text[:1200]}\n\n"
            f"Candidate Summary: {rec.get('candidate_summary', '')}"
        )

        metadata = {
            "calibration_id":    rid,
            "candidate_name":    rec.get("candidate_name", "Unknown"),
            "jd_role":           rec.get("jd_role", "Unknown"),
            "domain":            rec.get("domain", inp.get("domain", "")),
            "overall":           overall,
            "fit_level":         rec.get("fit_level", ""),
            "scores_json":       json.dumps(section_scores),
            "weights_json":      json.dumps(weights),
            "reasoning_json":    json.dumps(rec.get("section_reasoning", {})),
            "candidate_summary": rec.get("candidate_summary", ""),
            "strengths":         " | ".join(rec.get("strengths", [])),
            "gaps":              " | ".join(rec.get("gaps", [])),
            "hr_validated":      True,
            "source":            "calibration_claude",
        }

        try:
            chroma.add_to_collection(
                collection_name=COLLECTION,
                document=doc_text,
                metadata=metadata,
                doc_id=f"calib_{rid}",
            )
            print(f"[OK] {rid} — {rec.get('candidate_name')} | {overall}/10 | {rec.get('fit_level')}")
            ok += 1
        except Exception as e:
            print(f"[ERROR] {rid} — ChromaDB write failed: {e}")
            errors += 1

    print(f"\nDone. Ingested: {ok}  Errors: {errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest calibration scores into ChromaDB")
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_OUT,
        help="Path to the Claude-scored output JSONL file"
    )
    parser.add_argument(
        "--input-source", type=Path, default=INPUT_JSONL,
        help="Path to the calibration input JSONL (source of JD text). Defaults to batch 1 input."
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Output file not found: {args.input}")
        print("Run Claude with scripts/generate_calibration_prompt.md first,")
        print("then save its output to data/ground_truth/scoring/scoring_calibration_output.jsonl")
        sys.exit(1)

    if not args.input_source.exists():
        print(f"ERROR: Input source file not found: {args.input_source}")
        sys.exit(1)

    main(args.input, args.input_source)
