"""
LLM client — HR Multi-Agent System.

Uses Ollama local inference with Llama 3.3 70B Q4 on RunPod server.
All agents import get_llm() from here — single source of truth.

To switch back to Groq: replace ChatOllama with ChatGroq and restore
the GROQ_API_KEY check below.

Embeddings are NOT handled here — they remain fully local via
sentence-transformers through ChromaDB.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

from langchain_ollama import ChatOllama

from src.utils.logger import get_logger

logger = get_logger(__name__)

OLLAMA_MODEL    = "llama3.3:70b-instruct-q4_K_M"
OLLAMA_BASE_URL = "http://localhost:11434"


def ping_llm() -> bool:
    """
    Quick connectivity test — sends a minimal message to Ollama and verifies a response.
    Called on agent / app startup so failures surface immediately with a clear log.

    Returns:
        True if the connection is healthy, False on any error.
    """
    try:
        from langchain_core.messages import HumanMessage
        llm = get_llm(temperature=0.0)
        resp = llm.invoke([HumanMessage(content="Reply with the single word: ready")])
        answer = resp.content.strip().lower()
        logger.info(f"LLM ready — model={OLLAMA_MODEL}  response={answer!r}")
        return True
    except Exception as exc:
        logger.error(f"LLM NOT ready — {exc}")
        return False


def get_llm(temperature: float = 0.0) -> ChatOllama:
    """
    Return a ChatOllama instance for the local Ollama model.

    Args:
        temperature: 0.0 = deterministic (weight assignment, intent)
                     0.2 = slight variation (explain agent)
                     0.4 = conversational (general node)

    Usage:
        from src.llm.groq_client import get_llm

        llm = get_llm(temperature=0.0)
        response = llm.invoke(messages)

        # Structured output:
        structured = get_llm().with_structured_output(MySchema)
        result = structured.invoke(messages)
    """
    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
    )
    logger.debug(f"ChatOllama ready — model={OLLAMA_MODEL} temp={temperature}")
    return llm
