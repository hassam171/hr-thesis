"""
Ollama LLM client for HR Multi-Agent System.

This module provides a unified interface to interact with Ollama.
All agents use this client to ensure consistent LLM behavior.

Design Decisions:
- Model is FIXED (from config) - all agents use same model for fair comparison
- Temperature is FLEXIBLE - each agent chooses based on task needs
- Max tokens is FLEXIBLE - different tasks need different response lengths

Author: Hassam Kafeel
"""

import logging
import ollama
from src.utils.config import Config

logger = logging.getLogger(__name__)


class OllamaClient:
    """
    Client for interacting with Ollama LLM.

    Usage:
        # Create client with specific parameters
        llm = OllamaClient(temperature=0.1, max_tokens=500)

        # Send chat request
        messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Hello!"}
        ]
        response = llm.chat(messages)

    Parameters:
        temperature: Controls randomness (0.0 = deterministic, 1.0 = creative)
        max_tokens: Maximum length of response

    Examples by Agent:
        # Weight Assignment Agent - needs deterministic, short responses
        weight_llm = OllamaClient(temperature=0.0, max_tokens=100)

        # Scoring Agent - needs consistent, medium responses
        scoring_llm = OllamaClient(temperature=0.1, max_tokens=200)

        # Explanation Agent - allows creative, long responses
        explanation_llm = OllamaClient(temperature=0.5, max_tokens=800)
    """

    def __init__(self, temperature: float = 0.2, max_tokens: int = 1000):
        """
        Initialize Ollama client.

        Args:
            temperature: Response randomness (0.0-1.0)
                        0.0 = Deterministic (same input → same output)
                        0.1 = Mostly consistent (thesis default)
                        0.5 = Balanced creativity
                        1.0 = Maximum randomness

            max_tokens: Maximum response length in tokens
                       Approximate: 1 token ≈ 0.75 words
                       100 tokens ≈ 75 words (short JSON)
                       500 tokens ≈ 375 words (paragraph)
                       1000 tokens ≈ 750 words (detailed response)

        Note:
            Model is always read from Config.OLLAMA_MODEL (not configurable here).
            This ensures all agents use the same model for fair comparison.
        """
        # Model is FIXED - from config only (scientific consistency)
        self.model = Config.OLLAMA_MODEL

        # Parameters are FLEXIBLE - per agent need
        self.temperature = temperature
        self.max_tokens = max_tokens

        logger.info(
            f"Ollama client initialized | "
            f"model={self.model} | "
            f"temp={self.temperature} | "
            f"max_tokens={self.max_tokens}"
        )
        logger.debug(f"Using Ollama at: {Config.OLLAMA_BASE_URL}")

    def chat(self, messages: list) -> str:
        """
        Send chat request to Ollama.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
                     Format:
                     [
                         {"role": "system", "content": "You are..."},
                         {"role": "user", "content": "Do this..."}
                     ]

                     Roles:
                     - "system": Instructions/context for the LLM
                     - "user": The actual request/query
                     - "assistant": Previous LLM responses (for multi-turn)

        Returns:
            str: LLM response text
                If error occurs, returns "LLM_ERROR"

        Example:
            messages = [
                {
                    "role": "system",
                    "content": "You assign weights to resume sections"
                },
                {
                    "role": "user",
                    "content": "Job: Senior Engineer. Assign weights."
                }
            ]

            response = llm.chat(messages)
            # response = '{"skills": 0.35, "education": 0.25, ...}'
        """
        logger.debug(f"Sending {len(messages)} messages to LLM")

        # Log first message preview (usually system prompt)
        if messages:
            first_msg_preview = messages[0]['content'][:100]
            logger.debug(f"First message preview: {first_msg_preview}...")

        try:
            # Call Ollama
            response = ollama.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens  # Ollama's parameter name for max_tokens
                }
            )

            # Extract response text
            response_text = response["message"]["content"]

            logger.info(
                f"LLM response received | "
                f"length={len(response_text)} chars"
            )
            logger.debug(f"Response preview: {response_text[:200]}...")

            return response_text

        except Exception as e:
            # Log full error with traceback
            logger.error(f"Ollama request failed: {e}", exc_info=True)

            # Return error indicator (agents can check for this)
            return "LLM_ERROR"

    def __repr__(self):
        """
        String representation for debugging.

        Returns:
            str: Human-readable representation of client

        Example:
            >>> llm = OllamaClient(temperature=0.1, max_tokens=500)
            >>> print(llm)
            OllamaClient(model=llama3:8b, temp=0.1, max_tokens=500)
        """
        return (
            f"OllamaClient("
            f"model={self.model}, "
            f"temp={self.temperature}, "
            f"max_tokens={self.max_tokens})"
        )


# ========== EXAMPLE USAGE ==========
if __name__ == "__main__":
    """
    Test the Ollama client.
    Run: python src/llm/ollama_client.py
    """
    print("Testing Ollama Client...")
    print("=" * 50)

    # Create client
    llm = OllamaClient(temperature=0.2, max_tokens=100)
    print(f"Created: {llm}\n")

    # Test simple chat
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Answer in one sentence."
        },
        {
            "role": "user",
            "content": "What is Python?"
        }
    ]

    print("Sending test message to Ollama...")
    response = llm.chat(messages)

    print("\nResponse:")
    print("-" * 50)
    print(response)
    print("-" * 50)

    if response != "LLM_ERROR":
        print("\n✅ Ollama client is working!")
    else:
        print("\n❌ Ollama client failed!")
        print("Make sure Ollama is running: ollama serve")