from pathlib import Path
import yaml
from typing import Dict, Callable

def load_prompt_yaml(path: Path) -> Dict:
    """
    Load a YAML prompt file and return its contents as a dictionary.
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def build_extraction_prompt(prompt_config: Dict, resume_text: str) -> str:
    """
    Build the final extraction prompt string from YAML config
    and raw resume text.
    """

    sections_text = "\n".join(
        f"- {section}" for section in prompt_config.get("sections", [])
    )

    constraints_text = "\n".join(
        f"- {rule}" for rule in prompt_config.get("constraints", [])
    )

    section_rules_text = "\n".join(
        f"{key.replace('_', ' ').title()}:\n{value}"
        for key, value in prompt_config.get("section_rules", {}).items()
    )

    prompt = f"""
{prompt_config['role']}

TASK:
{prompt_config['task']}

SECTIONS:
{sections_text}

SECTION RULES:
{section_rules_text}

CONSTRAINTS:
{constraints_text}

OUTPUT INSTRUCTION:
{prompt_config['output_instruction']}

RESUME TEXT:
{resume_text}
"""

    return prompt.strip()

