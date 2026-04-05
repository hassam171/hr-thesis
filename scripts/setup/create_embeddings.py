"""
Create ChromaDB Embeddings for Few-Shot Weight Examples

Reads few_shot_weights.jsonl (15 JDs) and embeds them into ChromaDB.
Collection name: jd_few_shot_weights

Author: Hassam Kafeel
Usage:
    python scripts/create_embeddings.py
"""

import json
import sys
from pathlib import Path

import chromadb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import get_logger

GROUND_TRUTH_DIR = Path("data/ground_truth/weight_assignment")
VECTOR_DB_DIR    = Path("data/vector_db")
INPUT_FILE       = GROUND_TRUTH_DIR / "few_shot_weights.jsonl"
COLLECTION_NAME  = "jd_few_shot_weights"


def load_records(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"Line {i}: invalid JSON — {e}")
    return records


def build_metadata(jd: dict) -> dict:
    """Flatten JD into ChromaDB-compatible metadata (no nested dicts)."""
    w = jd["weights"]
    meta = jd.get("metadata", {})
    return {
        "jd_id":                 jd["jd_id"],
        "domain":                jd["domain"],
        "seniority":             jd["seniority"],
        "role_title":            jd["role_title"],
        "weight_basic_info":     w["basic_info"],
        "weight_skills":         w["skills"],
        "weight_experience":     w["experience"],
        "weight_education":      w["education"],
        "weight_self_evaluation":w["self_evaluation"],
        "reasoning":             jd.get("reasoning", ""),
        "role_type":             meta.get("role_type", ""),
        "remote":                str(meta.get("remote", False)),
        "years_required":        meta.get("years_required", ""),
    }


def main():
    logger = get_logger(__name__)

    logger.info("=" * 65)
    logger.info("CREATE EMBEDDINGS — jd_few_shot_weights")
    logger.info("=" * 65)

    # Load
    logger.info(f"Loading: {INPUT_FILE}")
    records = load_records(INPUT_FILE)
    logger.info(f"Loaded {len(records)} records")

    # ChromaDB
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))

    # Drop old collection if exists (clean slate)
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
        logger.info(f"Dropped existing collection: {COLLECTION_NAME}")

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Few-shot weight examples for Dynamic-Weight-Assign-Agent"},
    )
    logger.info(f"Created collection: {COLLECTION_NAME}")

    # Prepare
    documents = [r["jd_text"] for r in records]
    metadatas = [build_metadata(r) for r in records]
    ids       = [r["jd_id"] for r in records]

    # Embed
    logger.info("Embedding documents (may take 15–30s)...")
    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    logger.info(f"Embedded {len(documents)} documents")

    # Smoke test
    logger.info("Running retrieval smoke test...")
    test_queries = [
        "Senior Python developer 5+ years",
        "Entry level HR coordinator",
        "Mid level finance analyst remote",
    ]
    for q in test_queries:
        res = collection.query(query_texts=[q], n_results=3)
        top = res["metadatas"][0][0]
        dist = res["distances"][0][0]
        logger.info(f"  Query: '{q}'")
        logger.info(f"    Top match: {top['jd_id']} — {top['role_title']} (dist={dist:.3f})")
        logger.info(f"    Weights: sk={top['weight_skills']} ex={top['weight_experience']} ed={top['weight_education']}")

    logger.info("=" * 65)
    logger.info("DONE — embeddings created successfully")
    logger.info(f"Collection : {COLLECTION_NAME}")
    logger.info(f"Documents  : {len(records)}")
    logger.info(f"Location   : {VECTOR_DB_DIR}")
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
