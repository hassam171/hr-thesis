"""
Create Embeddings for Scored JDs

Generic script to create ChromaDB embeddings from any scored JSONL file.
Works for both hassam_scores and hr_scores.

Author: Hassam Kafeel
Usage:
    # For JD weights scored by you:
    python scripts/create_embeddings.py --input hassam_few_shot_scores.jsonl --collection jd_weights_hassam_few_shots

    # For JD weights scored by HR expert:
    python scripts/create_embeddings.py --input hr_few_shot_scores.jsonl --collection jd_weights_hr_few_shots

    # For resume extraction examples (future):
    python scripts/create_embeddings.py --input resume_extraction_examples.jsonl --collection resume_extraction_few_shots
"""

import json
import argparse
from pathlib import Path
import chromadb
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.utils.logger import get_logger


def create_embeddings(input_file: Path, collection_name: str):
    """
    Create ChromaDB embeddings from scored JDs.

    Args:
        input_file: Path to scored JSONL file
        collection_name: Name for the ChromaDB collection
    """
    logger = get_logger(__name__)

    logger.info("=" * 70)
    logger.info("CREATING EMBEDDINGS")
    logger.info("=" * 70)

    # Check if input file exists
    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}")
        return False

    logger.info(f"Input file: {input_file}")
    logger.info(f"Collection: {collection_name}")

    # Load scored JDs
    logger.info(f"Loading scored JDs from: {input_file}")
    logger.debug(f"Reading file: {input_file.absolute()}")

    scored_jds = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    jd = json.loads(line)
                    scored_jds.append(jd)
                    logger.debug(f"Loaded {jd['jd_id']}: {jd['role_title']}")
                except json.JSONDecodeError as e:
                    logger.error(f"Line {line_num}: Invalid JSON - {e}")
                    return False

    logger.info(f"✅ Loaded {len(scored_jds)} scored JDs")

    # Initialize ChromaDB
    vector_db_path = Path("data/vector_db")
    vector_db_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Initializing ChromaDB at: {vector_db_path}")
    logger.debug(f"ChromaDB absolute path: {vector_db_path.absolute()}")

    client = chromadb.PersistentClient(path=str(vector_db_path))

    # Delete existing collection if present
    try:
        client.delete_collection(collection_name)
        logger.info(f"Deleted existing collection: {collection_name}")
        logger.debug(f"Removed old collection to create fresh embeddings")
    except:
        logger.debug(f"No existing collection '{collection_name}' to delete")
        pass

    # Create collection
    logger.info(f"Creating collection: {collection_name}")
    collection = client.create_collection(
        name=collection_name,
        metadata={"description": f"Scored JD examples from {input_file.name}"}
    )
    logger.debug(f"Collection '{collection_name}' created successfully")

    # Prepare data for ChromaDB
    logger.info(f"Preparing {len(scored_jds)} JDs for embedding...")

    documents = []  # JD texts to embed
    metadatas = []  # Metadata including weights
    ids = []  # Unique IDs

    for jd in scored_jds:
        logger.debug(f"Processing {jd['jd_id']}: {jd['role_title']}")

        # Document is the JD text (gets embedded)
        documents.append(jd['jd_text'])

        # Metadata includes everything else (stored but not embedded)
        metadata = {
            'jd_id': jd['jd_id'],
            'domain': jd['domain'],
            'seniority': jd['seniority'],
            'role_title': jd['role_title'],

            # Weights - flatten for easy access
            'weight_basic_info': jd['weights']['basic_info'],
            'weight_skills': jd['weights']['skills'],
            'weight_experience': jd['weights']['experience'],
            'weight_education': jd['weights']['education'],
            'weight_self_evaluation': jd['weights']['self_evaluation'],

            # Optional
            'reasoning': jd.get('reasoning', ''),

            # Metadata fields if present
            'role_type': jd.get('metadata', {}).get('role_type', ''),
            'remote': str(jd.get('metadata', {}).get('remote', False)),
            'years_required': jd.get('metadata', {}).get('years_required', '')
        }

        metadatas.append(metadata)
        ids.append(jd['jd_id'])

        logger.debug(
            f"  Weights: skills={metadata['weight_skills']}, exp={metadata['weight_experience']}, edu={metadata['weight_education']}")

    # Add to collection (ChromaDB auto-embeds)
    logger.info("Creating embeddings (this may take 10-30 seconds)...")
    logger.debug("ChromaDB is converting JD texts to vector embeddings using sentence-transformers...")

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    logger.info(f"✅ Successfully created embeddings for {len(documents)} documents")
    logger.debug(f"All {len(documents)} JDs embedded and stored in ChromaDB collection '{collection_name}'")

    # Test retrieval
    logger.info(f"Testing retrieval...")
    test_query = "Senior Python developer with 5 years experience"
    logger.debug(f"Test query: '{test_query}'")

    results = collection.query(
        query_texts=[test_query],
        n_results=min(3, len(scored_jds))
    )

    logger.info(f"Query: '{test_query}'")
    logger.info(f"Retrieved {len(results['ids'][0])} similar examples:")

    for i, doc_id in enumerate(results['ids'][0], 1):
        metadata = results['metadatas'][0][i - 1]
        distance = results['distances'][0][i - 1]

        logger.info(f"  {i}. {doc_id} - {metadata['role_title']}")
        logger.info(
            f"     Distance: {distance:.3f} | Skills: {metadata['weight_skills']} | Exp: {metadata['weight_experience']}")

        logger.debug(f"  Full metadata for {doc_id}: {metadata}")

    logger.info("=" * 70)
    logger.info("✅ EMBEDDINGS CREATED SUCCESSFULLY!")
    logger.info(f"Collection: {collection_name}")
    logger.info(f"Documents: {len(scored_jds)}")
    logger.info(f"Location: {vector_db_path}")
    logger.info("Next step: Test embeddings with 'pytest tests/test_embeddings.py -v'")
    logger.info("=" * 70)

    return True


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(description='Create embeddings from scored JDs')
    parser.add_argument('--input', type=str, required=True,
                        help='Input JSONL file (e.g., hassam_few_shot_scores.jsonl)')
    parser.add_argument('--collection', type=str, required=True,
                        help='Collection name (e.g., jd_weights_hassam_few_shots, jd_weights_hr_few_shots)')

    args = parser.parse_args()

    # Construct full path
    input_file = Path("data/ground_truth/weight_assignment") / args.input

    # Create embeddings
    success = create_embeddings(input_file, args.collection)

    if not success:
        print("\n❌ Embedding creation failed! Check logs for details.")
        sys.exit(1)
    else:
        print("\n✅ Check logs/ folder for detailed logs!")


if __name__ == "__main__":
    main()