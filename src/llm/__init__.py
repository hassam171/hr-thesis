"""
LLM interaction layer for HR Multi-Agent System.

This package provides unified access to LLM capabilities.
"""

from .ollama_client import OllamaClient

__all__ = ["OllamaClient"]