"""
LLM client — HR Multi-Agent System.

Uses OpenRouter (OpenAI-compatible) cloud inference with Llama 3.3 70B.
All agents import get_llm() from here — single source of truth.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from src.utils.logger import get_logger

# Resolve .env from project root regardless of working directory
_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_ROOT / ".env", override=True)

logger = get_logger(__name__)

OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_API_KEY = os.getenv("ROUTER_API_KEY", "")


def ping_llm() -> bool:
    """Quick connectivity test."""
    try:
        from langchain_core.messages import HumanMessage
        llm = get_llm(temperature=0.0)
        resp = llm.invoke([HumanMessage(content="Reply with the single word: ready")])
        answer = resp.content.strip().lower()
        logger.info(f"LLM ready — model={OPENROUTER_MODEL}  response={answer!r}")
        return True
    except Exception as exc:
        logger.error(f"LLM NOT ready — {exc}")
        return False


def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    """
    Return a ChatOpenAI instance routed through OpenRouter.

    Args:
        temperature: 0.0 = deterministic, 0.2 = slight variation, 0.4 = conversational
    """
    llm = ChatOpenAI(
        model=OPENROUTER_MODEL,
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
        temperature=temperature,
    )
    logger.debug(f"ChatOpenAI(OpenRouter) ready — model={OPENROUTER_MODEL} temp={temperature}")
    return llm
