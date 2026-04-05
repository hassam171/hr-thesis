"""
LLM interaction layer — HR Multi-Agent System.

All agents use get_llm() from groq_client for inference.
Embeddings remain local via sentence-transformers (see src/vector_store/).
"""

from .groq_client import get_llm

__all__ = ["get_llm"]
