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

    def collection_info(self) -> dict:
        """Return basic collection stats — useful for diagnostics."""
        return {
            "name":  Config.WEIGHT_COLLECTION_NAME,
            "count": self._collection.count(),
            "path":  str(Config.VECTOR_DB_DIR),
        }
