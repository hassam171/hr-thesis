"""
Seed Scoring Examples — Pre-populate ChromaDB `scoring_examples` Collection

Reads scoring_few_shot.jsonl (15 human-annotated pairs, stratified by
domain and fit level) and writes them to the ChromaDB `scoring_examples`
collection so the Resume Scoring Agent has few-shot calibration from the
very first run — no cold start.

This mirrors how the weight agent uses few_shot_weights.jsonl to seed
the jd_few_shot_weights collection before any weight assignment is done.

Retrieval mechanism (matches how the scoring agent queries):
  Document stored  : JD text (full, ~1000 chars)
  Query at run time: JD text of the candidate being scored
  Similarity metric: L2 distance on all-MiniLM-L6-v2 embeddings

This ensures retrieved examples are semantically close in role, domain,
and seniority — NOT just in candidate name or score value.

Usage:
    python scripts/tools/seed_scoring_examples.py           # seed all 15
    python scripts/tools/seed_scoring_examples.py --clear   # clear + re-seed
    python scripts/tools/seed_scoring_examples.py --check   # just show status

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config import Config
from src.utils.logger import get_logger
from src.vector_store.chroma_manager import ChromaManager

logger = get_logger(__name__)

FEW_SHOT_FILE    = Path("data/ground_truth/scoring/scoring_few_shot.jsonl")
COLLECTION_NAME  = "scoring_examples"


def load_few_shot() -> list[dict]:
    if not FEW_SHOT_FILE.exists():
        raise FileNotFoundError(f"Few-shot file not found: {FEW_SHOT_FILE}")
    records = []
    with open(FEW_SHOT_FILE, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def seed(records: list[dict], chroma: ChromaManager, clear: bool = False) -> int:
    """
    Write all records to ChromaDB scoring_examples.
    Returns number of records written.
    """
    col = chroma._get_or_create_collection(COLLECTION_NAME)

    if clear:
        existing_ids = col.get()["ids"]
        if existing_ids:
            col.delete(ids=existing_ids)
            print(f"  Cleared {len(existing_ids)} existing documents from '{COLLECTION_NAME}'")

    written = 0
    for rec in records:
        pair_id      = rec["pair_id"]
        jd_text      = rec["jd_text"]
        scores       = rec["scores"]
        weights      = rec["weights"]
        fit_level    = rec["fit_level"]
        overall      = rec["overall"]
        jd_role      = rec["jd_role"]
        jd_domain    = rec["jd_domain"]
        jd_seniority = rec.get("jd_seniority", "unknown")
        candidate    = rec.get("candidate_name", "Unknown")
        tier         = rec.get("university_tier", "unknown")
        strengths    = "; ".join(rec.get("strengths", []))
        gaps         = "; ".join(rec.get("gaps", []))
        reasoning    = rec.get("reasoning", "")[:300]

        doc_id = f"seed_{pair_id}"

        try:
            col.upsert(
                ids=[doc_id],
                documents=[jd_text],   # JD text is the embedding document
                metadatas=[{
                    "pair_id":        pair_id,
                    "candidate_name": candidate,
                    "jd_role":        jd_role,
                    "jd_domain":      jd_domain,
                    "jd_seniority":   jd_seniority,
                    "overall":        overall,
                    "fit_level":      fit_level,
                    "scores_json":    json.dumps(scores),
                    "weights_json":   json.dumps(weights),
                    "strengths":      strengths,
                    "gaps":           gaps,
                    "reasoning":      reasoning,
                    "university_tier": tier,
                    "hr_validated":   True,   # human annotator ground truth
                    "source":         "few_shot_seed",
                }],
            )
            written += 1
            print(f"  Seeded {doc_id}  domain={jd_domain}  fit={fit_level}  overall={overall}")
        except Exception as e:
            print(f"  ERROR seeding {doc_id}: {e}")

    return written


def check_status(chroma: ChromaManager) -> None:
    col = chroma._get_or_create_collection(COLLECTION_NAME)
    count = col.count()
    print(f"\n  Collection '{COLLECTION_NAME}': {count} documents")
    if count > 0:
        results = col.get(limit=count)
        from collections import Counter
        domains  = Counter(m.get("jd_domain", "?") for m in results["metadatas"])
        fits     = Counter(m.get("fit_level", "?") for m in results["metadatas"])
        sources  = Counter(m.get("source", "?") for m in results["metadatas"])
        print(f"  By domain  : {dict(domains)}")
        print(f"  By fit level: {dict(fits)}")
        print(f"  By source  : {dict(sources)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed ChromaDB scoring_examples collection")
    parser.add_argument("--clear", action="store_true",
                        help="Clear existing docs before seeding (full re-seed)")
    parser.add_argument("--check", action="store_true",
                        help="Show collection status without seeding")
    args = parser.parse_args()

    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print(f"\n  ChromaDB path : {Config.VECTOR_DB_DIR}")
    print(f"  Few-shot file : {FEW_SHOT_FILE}")
    print(f"  Collection    : {COLLECTION_NAME}")

    chroma = ChromaManager()

    if args.check:
        check_status(chroma)
        return

    print(f"\n  Loading few-shot seeds...")
    records = load_few_shot()
    print(f"  Loaded {len(records)} records")
    print(f"  Seeding... (clear={args.clear})\n")

    written = seed(records, chroma, clear=args.clear)

    print(f"\n  Done — {written}/{len(records)} records seeded to '{COLLECTION_NAME}'")
    check_status(chroma)


if __name__ == "__main__":
    main()
