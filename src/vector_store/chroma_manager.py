"""
ChromaDB Manager — retrieval layer for all agents.

Provides relevance-filtered few-shot retrieval from the jd_few_shot_weights
collection. Only returns examples whose L2 distance is within the configured
threshold — ensuring irrelevant examples are never injected into prompts.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb

from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class FewShotExample:
    """A single retrieved few-shot example with its relevance distance."""
    jd_id:      str
    role_title: str
    seniority:  str
    domain:     str
    weights: dict[str, float]
    reasoning:  str
    distance:   float

    def __str__(self) -> str:
        w = self.weights
        return (
            f"{self.role_title} ({self.seniority.upper()}, {self.domain})\n"
            f"  Weights: basic_info={w['basic_info']} | skills={w['skills']} | "
            f"experience={w['experience']} | education={w['education']} | "
            f"self_evaluation={w['self_evaluation']}\n"
            f"  Reasoning: {self.reasoning}"
        )


class ChromaManager:
    """
    Manages ChromaDB collections for the multi-agent system.

    Relevance filtering: only returns examples with L2 distance <= threshold.
    This prevents injecting semantically irrelevant examples into agent prompts,
    which would degrade LLM output quality.
    """

    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(
            path=str(Config.VECTOR_DB_DIR)
        )
        self._collection = self._client.get_collection(
            Config.WEIGHT_COLLECTION_NAME
        )
        logger.debug(
            f"ChromaManager connected — collection '{Config.WEIGHT_COLLECTION_NAME}' "
            f"({self._collection.count()} docs)"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve_similar_jds(
        self,
        query_text: str,
        n: int = 3,
        threshold: float | None = None,
    ) -> list[FewShotExample]:
        """
        Retrieve the top-N most similar JDs to the query.

        Args:
            query_text: Raw JD text (or any descriptive string).
            n:          Maximum number of examples to return.
            threshold:  Maximum L2 distance to accept. Defaults to
                        Config.RELEVANCE_THRESHOLD. Pass None to disable
                        filtering (returns all n results regardless of distance).

        Returns:
            List of FewShotExample objects ordered by ascending distance.
            May be shorter than n if fewer results pass the threshold.
        """
        if threshold is None:
            threshold = Config.RELEVANCE_THRESHOLD

        total = self._collection.count()
        n_query = min(n, total)

        results = self._collection.query(
            query_texts=[query_text],
            n_results=n_query,
        )

        ids        = results["ids"][0]
        metadatas  = results["metadatas"][0]
        distances  = results["distances"][0]

        examples: list[FewShotExample] = []
        skipped = 0

        for doc_id, meta, dist in zip(ids, metadatas, distances):
            if dist > threshold:
                logger.debug(
                    f"Skipping {doc_id} — distance {dist:.3f} > threshold {threshold}"
                )
                skipped += 1
                continue

            examples.append(FewShotExample(
                jd_id=meta["jd_id"],
                role_title=meta["role_title"],
                seniority=meta["seniority"],
                domain=meta["domain"],
                weights={
                    "basic_info":      meta["weight_basic_info"],
                    "skills":          meta["weight_skills"],
                    "experience":      meta["weight_experience"],
                    "education":       meta["weight_education"],
                    "self_evaluation": meta["weight_self_evaluation"],
                },
                reasoning=meta.get("reasoning", ""),
                distance=dist,
            ))

        logger.info(
            f"ChromaDB query: retrieved {len(examples)} relevant examples "
            f"({skipped} filtered out, threshold={threshold})"
        )
        return examples

    def add_feedback_document(
        self,
        jd_text: str,
        feedback_id: int,
        corrected_weights: dict[str, float],
        role_title: str = "HR Correction",
        seniority: str = "unknown",
        domain: str = "hr_correction",
        reasoning: str = "",
    ) -> str:
        """
        Write an HR-validated weight correction back to ChromaDB as a new few-shot.

        The document is stored with:
          - source = "hr_correction"
          - human_validated = True
          - jd_id = "feedback_{feedback_id}"

        These corrections are retrieved alongside normal few-shots during inference
        and carry the same relevance-filtering logic. The `human_validated` flag
        allows evaluation scripts to identify and report on the quality of the
        feedback loop.

        Args:
            jd_text:           Full JD text (used as the embedding document).
            feedback_id:       DB row id from weight_feedback table.
            corrected_weights: HR-validated weights dict (must sum to 10.0).
            role_title:        Optional role title for the few-shot display.
            seniority:         Optional seniority label (entry/mid/senior/unknown).
            domain:            Optional domain label.
            reasoning:         Free-text rationale provided by HR.

        Returns:
            The ChromaDB document id ("feedback_{feedback_id}").
        """
        doc_id = f"feedback_{feedback_id}"
        self._collection.add(
            ids=[doc_id],
            documents=[jd_text],
            metadatas=[{
                "jd_id":                   doc_id,
                "role_title":              role_title,
                "seniority":               seniority,
                "domain":                  domain,
                "weight_basic_info":       corrected_weights["basic_info"],
                "weight_skills":           corrected_weights["skills"],
                "weight_experience":       corrected_weights["experience"],
                "weight_education":        corrected_weights["education"],
                "weight_self_evaluation":  corrected_weights["self_evaluation"],
                "reasoning":               reasoning,
                "source":                  "hr_correction",
                "human_validated":         True,
            }],
        )
        logger.info(
            f"Feedback document added to ChromaDB: id={doc_id} "
            f"domain={domain} seniority={seniority}"
        )
        return doc_id

    def collection_info(self) -> dict:
        """Return basic collection stats — useful for diagnostics."""
        return {
            "name":  Config.WEIGHT_COLLECTION_NAME,
            "count": self._collection.count(),
            "path":  str(Config.VECTOR_DB_DIR),
        }

    # ── Generic multi-collection API (used by scoring agent) ──────────────────

    def _get_or_create_collection(self, collection_name: str):
        """Get or create a named ChromaDB collection."""
        try:
            return self._client.get_collection(collection_name)
        except Exception:
            return self._client.get_or_create_collection(collection_name)

    def query_similar(
        self,
        query_text: str,
        n_results: int = 3,
        threshold: float | None = None,
    ) -> list[dict]:
        """
        Query the default weight collection for similar JDs.
        Returns list of dicts with 'weights', 'role_title', 'domain', 'distance'.
        Used by scoring agent to retrieve JD weights.
        """
        if threshold is None:
            threshold = Config.RELEVANCE_THRESHOLD

        total = self._collection.count()
        if total == 0:
            return []

        n_query = min(n_results, total)
        results = self._collection.query(
            query_texts=[query_text],
            n_results=n_query,
        )

        output = []
        for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
            if threshold is not None and dist > threshold:
                continue
            output.append({
                "weights": {
                    "basic_info":      meta.get("weight_basic_info", 1.0),
                    "skills":          meta.get("weight_skills", 3.0),
                    "experience":      meta.get("weight_experience", 3.5),
                    "education":       meta.get("weight_education", 2.0),
                    "self_evaluation": meta.get("weight_self_evaluation", 0.5),
                },
                "role_title": meta.get("role_title", ""),
                "domain":     meta.get("domain", ""),
                "distance":   dist,
            })
        return output

    def query_collection(
        self,
        collection_name: str,
        query_text: str,
        n_results: int = 3,
    ) -> list[dict]:
        """
        Query any named collection (e.g. 'scoring_examples').
        Returns list of dicts with 'document', 'metadata', 'distance'.
        Returns empty list if collection doesn't exist or is empty.
        """
        try:
            col = self._get_or_create_collection(collection_name)
            if col.count() == 0:
                return []
            n_query = min(n_results, col.count())
            results = col.query(query_texts=[query_text], n_results=n_query)
            output = []
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                output.append({"document": doc, "metadata": meta, "distance": dist})
            return output
        except Exception as e:
            logger.warning(f"query_collection '{collection_name}' failed: {e}")
            return []

    def add_to_collection(
        self,
        collection_name: str,
        document: str,
        metadata: dict,
        doc_id: str,
    ) -> None:
        """
        Add or update a document in a named collection.
        Creates the collection if it doesn't exist.
        """
        try:
            col = self._get_or_create_collection(collection_name)
            # Use upsert to avoid duplicate-id errors
            col.upsert(
                ids=[doc_id],
                documents=[document],
                metadatas=[metadata],
            )
            logger.debug(f"ChromaDB upsert: collection='{collection_name}' id='{doc_id}'")
        except Exception as e:
            logger.warning(f"add_to_collection '{collection_name}' failed: {e}")
