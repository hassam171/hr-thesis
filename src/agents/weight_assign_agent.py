"""
Dynamic Weight Assignment Agent

Analyses a job description and assigns importance weights to the five resume
sections used throughout the recruitment pipeline:
    basic_info | skills | experience | education | self_evaluation

Architecture
------------
1. Retrieve top-3 semantically similar few-shot examples from ChromaDB.
   Examples whose L2 distance exceeds RELEVANCE_THRESHOLD are discarded —
   no irrelevant examples are ever injected into the prompt.
2. Assemble a structured prompt:
      SYSTEM  — rubric + company policy (from system_prompt.yaml)
      USER    — job description + retrieved few-shots (if any)
3. Call Ollama (llama3:8b) with format="json" to force structured output.
4. Parse the JSON response and validate it against WeightSchema.
5. On validation failure retry up to MAX_RETRIES times, forwarding the
   exact error message so the model can self-correct.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
Supervisor: Dr. Sumaira Kausar
University: Bahria University Islamabad
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from src.schemas.weight_schema import WeightSchema
from src.utils.config import Config
from src.utils.logger import get_logger
from src.vector_store.chroma_manager import ChromaManager, FewShotExample

logger = get_logger(__name__)

# ── constants ──────────────────────────────────────────────────────────────
MAX_RETRIES   = 4          # total attempts = 1 + MAX_RETRIES = 5
TEMPERATURE   = 0.0        # deterministic — weight assignment must be consistent
SYSTEM_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent
    / "prompts" / "weight_assignment" / "system_prompt.yaml"
)


# ── result dataclass ────────────────────────────────────────────────────────
@dataclass
class WeightAssignResult:
    """Structured output from the Weight Assign Agent."""
    weights:        WeightSchema
    few_shots_used: int
    attempts:       int
    latency_ms:     float
    few_shot_ids:   list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "weights":        self.weights.to_dict(),
            "few_shots_used": self.few_shots_used,
            "attempts":       self.attempts,
            "latency_ms":     round(self.latency_ms, 1),
            "few_shot_ids":   self.few_shot_ids,
        }

    def __str__(self) -> str:
        w = self.weights
        lines = [
            "┌─ Weight Assignment Result " + "─" * 38,
            f"│  basic_info      : {w.basic_info}",
            f"│  skills          : {w.skills}",
            f"│  experience      : {w.experience}",
            f"│  education       : {w.education}",
            f"│  self_evaluation : {w.self_evaluation}",
            f"│  ── total ──────── {sum(w.to_dict().values()):.1f}",
            f"│  few-shots used  : {self.few_shots_used}  {self.few_shot_ids}",
            f"│  attempts        : {self.attempts}",
            f"│  latency         : {self.latency_ms:.0f} ms",
            "└" + "─" * 64,
        ]
        return "\n".join(lines)


# ── agent ───────────────────────────────────────────────────────────────────
class WeightAssignAgent:
    """
    Dynamic Weight Assignment Agent.

    Usage
    -----
    agent = WeightAssignAgent()
    result = agent.run(jd_text)
    print(result)          # pretty table
    result.weights         # WeightSchema object
    result.to_dict()       # serialisable dict
    """

    def __init__(self) -> None:
        self._llm = ChatOllama(
            model=Config.OLLAMA_MODEL,
            base_url=Config.OLLAMA_BASE_URL,
            temperature=TEMPERATURE,
            format="json",          # force Ollama to output valid JSON
        )
        self._chroma   = ChromaManager()
        self._prompt   = self._load_prompt_yaml()
        self._system   = self._build_system_message()
        logger.info(
            f"WeightAssignAgent ready — model={Config.OLLAMA_MODEL} "
            f"temp={TEMPERATURE}"
        )

    # ── public ──────────────────────────────────────────────────────────────

    def run(self, jd_text: str) -> WeightAssignResult:
        """
        Assign weights for a single job description.

        Args:
            jd_text: Raw job description text (any length).

        Returns:
            WeightAssignResult with validated WeightSchema.

        Raises:
            RuntimeError: If all retry attempts are exhausted.
        """
        if not jd_text or not jd_text.strip():
            raise ValueError("jd_text must not be empty")

        start = time.monotonic()
        logger.info("WeightAssignAgent.run() — starting")

        # 1. Retrieve relevant few-shots
        few_shots = self._chroma.retrieve_similar_jds(jd_text, n=3)
        logger.info(
            f"Few-shots retrieved: {len(few_shots)} "
            f"(ids: {[e.jd_id for e in few_shots]})"
        )

        # 2. Build user message
        user_msg = self._build_user_message(jd_text, few_shots)

        # 3. Attempt LLM call with retries
        last_error: str | None = None
        last_raw: dict | None  = None   # last parsed-but-invalid dict (for correction hints)

        for attempt in range(1, MAX_RETRIES + 2):
            logger.debug(f"Attempt {attempt}/{MAX_RETRIES + 1}")

            full_user = user_msg
            if last_error:
                correction = (
                    f"\n\nYour previous response failed validation.\n"
                    f"Error: {last_error}\n"
                )
                if last_raw:
                    actual_sum = sum(last_raw.values())
                    correction += (
                        f"You returned: {last_raw}\n"
                        f"Their sum = {actual_sum:.2f} but must equal exactly 10.0.\n"
                        f"Allowed ranges: basic_info [0.5-1.5], skills [2.0-4.0], "
                        f"experience [2.0-5.0], education [1.0-3.0], "
                        f"self_evaluation [0.5-1.5].\n"
                    )
                correction += (
                    "Return ONLY the corrected JSON object. "
                    "Double-check: add all five values — they must total exactly 10.0."
                )
                full_user += correction

            messages = [
                SystemMessage(content=self._system),
                HumanMessage(content=full_user),
            ]

            try:
                response  = self._llm.invoke(messages)
                raw_dict  = self._extract_json(response.content)
                last_raw  = raw_dict          # save for correction hint on next retry
                weights   = WeightSchema(**raw_dict)

                latency = (time.monotonic() - start) * 1000
                logger.info(
                    f"Weights assigned on attempt {attempt} — "
                    f"skills={weights.skills} exp={weights.experience} "
                    f"edu={weights.education} latency={latency:.0f}ms"
                )
                return WeightAssignResult(
                    weights=weights,
                    few_shots_used=len(few_shots),
                    attempts=attempt,
                    latency_ms=latency,
                    few_shot_ids=[e.jd_id for e in few_shots],
                )

            except json.JSONDecodeError as exc:
                last_error = str(exc)
                last_raw   = None
                logger.warning(f"Attempt {attempt} JSON parse failed: {last_error[:120]}")
            except (ValidationError, ValueError) as exc:
                last_error = str(exc)
                logger.warning(f"Attempt {attempt} validation failed: {last_error[:120]}")

        latency = (time.monotonic() - start) * 1000
        raise RuntimeError(
            f"WeightAssignAgent failed after {MAX_RETRIES + 1} attempts. "
            f"Last error: {last_error}"
        )

    # ── private helpers ─────────────────────────────────────────────────────

    def _load_prompt_yaml(self) -> dict:
        with open(SYSTEM_PROMPT_PATH, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        logger.debug(f"Loaded prompt YAML: {list(data.keys())}")
        return data

    def _build_system_message(self) -> str:
        """Concatenate YAML sections into a single system message string."""
        p = self._prompt
        sections = [
            p["role"],
            p["task"],
            p["weight_ranges"],
            p["rubric_guidelines"],
            p["company_policy"],
            p["output_format"],
            p["constraints"],
        ]
        return "\n\n".join(s.strip() for s in sections)

    def _build_user_message(
        self, jd_text: str, few_shots: list[FewShotExample]
    ) -> str:
        """Build the user-turn message: JD + few-shot block."""
        parts = [f"JOB DESCRIPTION:\n{jd_text.strip()}"]

        if few_shots:
            block = self._build_few_shot_block(few_shots)
        else:
            block = (
                "NOTE: No similar reference examples found in the knowledge base.\n"
                "Apply the rubric and company policy directly to assign weights.\n\n"
                "REMINDER — valid output format (values must sum to exactly 10.0):\n"
                '{"basic_info": 1.0, "skills": 3.0, "experience": 3.5, '
                '"education": 2.0, "self_evaluation": 0.5}'
            )

        parts.append(block)
        parts.append("Assign weights for the job description above.")
        return "\n\n".join(parts)

    @staticmethod
    def _build_few_shot_block(few_shots: list[FewShotExample]) -> str:
        """Format retrieved examples as calibration guidance."""
        lines = [
            f"REFERENCE EXAMPLES ({len(few_shots)} similar roles scored previously):",
            "Use these for calibration only — your weights must reflect the JD above.\n",
        ]
        for i, ex in enumerate(few_shots, 1):
            w = ex.weights
            lines.append(
                f"Example {i} — {ex.role_title} "
                f"({ex.seniority.upper()}, {ex.domain}, dist={ex.distance:.3f}):"
            )
            lines.append(
                f"  Weights: basic_info={w['basic_info']} | skills={w['skills']} | "
                f"experience={w['experience']} | education={w['education']} | "
                f"self_evaluation={w['self_evaluation']}"
            )
            lines.append(f"  Reasoning: {ex.reasoning}\n")
        return "\n".join(lines)

    @staticmethod
    def _extract_json(content: str) -> dict:
        """
        Robustly extract a JSON object from LLM response text.

        Handles three cases:
          1. Response is already clean JSON          → direct parse
          2. Response has markdown fences             → strip and parse
          3. Response has prose + embedded JSON       → regex extraction
        """
        text = content.strip()

        # Case 1: direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Case 2: markdown fences  ```json { ... } ```
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fenced:
            return json.loads(fenced.group(1))

        # Case 3: find first { ... } block
        brace = re.search(r"\{[^{}]+\}", text, re.DOTALL)
        if brace:
            return json.loads(brace.group(0))

        raise ValueError(
            f"No JSON object found in LLM response. "
            f"First 200 chars: {text[:200]!r}"
        )
