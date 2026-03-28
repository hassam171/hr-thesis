"""
Test Embedding Quality

Tests that embeddings are created correctly and retrieval works well.

Author: Hassam Kafeel
Usage: pytest tests/test_embeddings.py -v
"""

import pytest
from pathlib import Path
import chromadb
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.utils.logger import get_logger

# Get logger for tests
logger = get_logger(__name__)


class TestEmbeddings:
    """Test embedding creation and retrieval."""

    @pytest.fixture(scope="class")
    def chroma_client(self):
        """Get ChromaDB client."""
        logger.info("Initializing ChromaDB client for tests...")
        vector_db_path = Path("data/vector_db")

        if not vector_db_path.exists():
            logger.error(f"Vector DB not found at: {vector_db_path}")
            pytest.skip("Vector DB not created yet. Run create_embeddings.py first.")

        logger.debug(f"ChromaDB path: {vector_db_path.absolute()}")
        client = chromadb.PersistentClient(path=str(vector_db_path))
        logger.info("✅ ChromaDB client initialized")
        return client

    @pytest.fixture(scope="class")
    def collection(self, chroma_client):
        """Get the jd_weights_hassam_few_shots collection."""
        logger.info("Loading collection: jd_weights_hassam_few_shots")
        try:
            collection = chroma_client.get_collection("jd_weights_hassam_few_shots")
            logger.info("✅ Collection loaded successfully")
            logger.debug(f"Collection metadata: {collection.metadata}")
            return collection
        except Exception as e:
            logger.error(f"Collection not found: {e}")
            pytest.skip("Collection 'jd_weights_hassam_few_shots' not found. Run create_embeddings.py first.")

    def test_collection_exists(self, chroma_client):
        """Test that collection was created."""
        logger.info("Test: Checking if collection exists...")
        collections = chroma_client.list_collections()
        collection_names = [c.name for c in collections]

        logger.debug(f"Available collections: {collection_names}")

        assert "jd_weights_hassam_few_shots" in collection_names, \
            "Collection 'jd_weights_hassam_few_shots' not found!"

        logger.info("✅ Collection 'jd_weights_hassam_few_shots' exists")

    def test_correct_number_of_documents(self, collection):
        """Test that 15 documents were added."""
        logger.info("Test: Checking document count...")
        count = collection.count()
        logger.debug(f"Document count: {count}")

        assert count == 15, f"Expected 15 documents, got {count}"
        logger.info(f"✅ Correct document count: {count}")

    def test_documents_have_text(self, collection):
        """Test that documents have JD text."""
        result = collection.get(limit=1)

        assert len(result['documents']) > 0, "No documents found!"
        assert len(result['documents'][0]) > 50, "Document text too short!"

    def test_metadata_has_weights(self, collection):
        """Test that metadata includes weights."""
        result = collection.get(limit=1)

        metadata = result['metadatas'][0]

        # Check weight fields
        weight_fields = [
            'weight_basic_info',
            'weight_skills',
            'weight_experience',
            'weight_education',
            'weight_self_evaluation'
        ]

        for field in weight_fields:
            assert field in metadata, f"Missing weight field: {field}"
            assert isinstance(metadata[field], (int, float)), \
                f"{field} should be numeric, got {type(metadata[field])}"

    def test_weights_sum_to_10(self, collection):
        """Test that stored weights sum to 10.0."""
        logger.info("Test: Validating weight sums...")
        result = collection.get(limit=15)  # Get all

        errors = []
        for i, metadata in enumerate(result['metadatas'], 1):
            total = (
                    metadata['weight_basic_info'] +
                    metadata['weight_skills'] +
                    metadata['weight_experience'] +
                    metadata['weight_education'] +
                    metadata['weight_self_evaluation']
            )

            logger.debug(f"{metadata['jd_id']}: Sum = {total}")

            if abs(total - 10.0) >= 0.01:
                errors.append(f"{metadata['jd_id']}: Sum={total}")

        if errors:
            logger.error(f"Weight sum errors: {errors}")

        assert len(errors) == 0, f"Weights don't sum to 10.0: {errors}"
        logger.info("✅ All weights sum to 10.0")

    def test_retrieval_returns_results(self, collection):
        """Test that retrieval works."""
        logger.info("Test: Checking retrieval functionality...")
        query = "Senior Python developer"
        logger.debug(f"Test query: '{query}'")

        results = collection.query(
            query_texts=[query],
            n_results=3
        )

        logger.debug(f"Retrieved {len(results['ids'][0])} results")

        assert len(results['ids']) > 0, "No results returned!"
        assert len(results['ids'][0]) == 3, "Should return 3 results"

        logger.info(f"✅ Retrieval works: {len(results['ids'][0])} results returned")

    def test_retrieval_includes_weights(self, collection):
        """Test that retrieved results include weights."""
        results = collection.query(
            query_texts=["Senior Python developer"],
            n_results=1
        )

        metadata = results['metadatas'][0][0]

        assert 'weight_skills' in metadata, "Retrieved metadata missing weights!"
        assert metadata['weight_skills'] > 0, "Weight should be positive!"

    def test_senior_retrieves_senior(self, collection):
        """Test that senior queries retrieve senior JDs."""
        results = collection.query(
            query_texts=["Senior engineer with 7+ years experience"],
            n_results=3
        )

        # Check that at least one result is senior
        seniorities = [m['seniority'] for m in results['metadatas'][0]]

        assert 'senior' in seniorities, \
            "Senior query should retrieve at least one senior JD!"

    def test_technical_retrieves_technical(self, collection):
        """Test that technical queries retrieve technical roles."""
        results = collection.query(
            query_texts=["Python developer with Django and React"],
            n_results=3
        )

        # Check that results are technical
        role_types = [m.get('role_type', '') for m in results['metadatas'][0]]

        # At least one should be technical
        assert any('technical' in rt for rt in role_types), \
            "Technical query should retrieve technical roles!"

    def test_distance_ordering(self, collection):
        """Test that results are ordered by similarity (distance)."""
        results = collection.query(
            query_texts=["Software engineer"],
            n_results=5
        )

        distances = results['distances'][0]

        # Distances should be in ascending order (most similar first)
        for i in range(len(distances) - 1):
            assert distances[i] <= distances[i + 1], \
                "Results should be ordered by similarity (ascending distance)!"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])