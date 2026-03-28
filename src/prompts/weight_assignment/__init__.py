"""
Weight assignment prompt templates.

Contains YAML prompt for Weight-Assign-Agent to analyze job descriptions
and assign importance weights to resume sections.

Author: Hassam Kafeel
"""

from pathlib import Path

# Convenience constant
SYSTEM_PROMPT_PATH = Path(__file__).parent / "system_prompt.yaml"

__all__ = ["SYSTEM_PROMPT_PATH"]