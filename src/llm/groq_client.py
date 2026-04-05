"""
Groq LLM client — HR Multi-Agent System.

Replaces OllamaClient. Uses Groq cloud inference with Llama 3.3 70B.
All agents import get_llm() from here — single source of truth.

Embeddings are NOT handled here — they remain fully local via
sentence-transformers through ChromaDB.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

from langchain_groq import ChatGroq

from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def ping_llm() -> bool:
    """
    Quick connectivity test — sends a minimal message to Groq and verifies a response.
    Called on agent / app startup so failures surface immediately with a clear log.

    Returns:
        True if the connection is healthy, False on any error.

    Usage:
        from src.llm.groq_client import ping_llm
        ping_llm()   # logs result; call before running evals or serving the app
    """
    try:
        from langchain_core.messages import HumanMessage
        llm = get_llm(temperature=0.0)
        resp = llm.invoke([HumanMessage(content="Reply with the single word: ready")])
        answer = resp.content.strip().lower()
        logger.info(f"LLM ready — model={Config.GROQ_MODEL}  response={answer!r}")
        return True
    except Exception as exc:
        logger.error(f"LLM NOT ready — {exc}")
        return False


def get_llm(temperature: float = 0.0) -> ChatGroq:
    """
    Return a ChatGroq instance for the configured model.

    Args:
        temperature: 0.0 = deterministic (weight assignment, intent)
                     0.3 = slight variation (leave reasoning)
                     0.4 = conversational (general node)

    Usage:
        from src.llm.groq_client import get_llm

        llm = get_llm(temperature=0.0)
        response = llm.invoke(messages)

        # Structured output (preferred over manual JSON parsing):
        structured = get_llm().with_structured_output(MySchema)
        result = structured.invoke(messages)   # returns MySchema directly
    """
    if not Config.GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to your .env file.\n"
            "Get a free key at: https://console.groq.com"
        )

    llm = ChatGroq(
        model=Config.GROQ_MODEL,
        api_key=Config.GROQ_API_KEY,
        temperature=temperature,
    )
    logger.debug(f"ChatGroq ready — model={Config.GROQ_MODEL} temp={temperature}")
    return llm
