"""
Intent Classification Agent — shared entry point for all modules.

Takes a raw user message + user role, returns a structured IntentResult
with: intent, confidence, extracted slots, missing slots, follow-up question.

Used by the LangGraph orchestrator before any domain agent is called.
Future agents (scoring, finance, etc.) never need to touch this file —
they just register new intents in permissions.py and add a node in
main_graph.py.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

from src.graph.permissions import Intent, SLOT_SCHEMAS, INTENT_LABELS
from src.llm.groq_client import get_llm
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

PROMPT_PATH = (
    Path(__file__).resolve().parent.parent
    / "prompts" / "intent" / "system_prompt.yaml"
)
TEMPERATURE  = 0.0
MAX_RETRIES  = 2


# ── output schema ─────────────────────────────────────────────────────────────

class IntentResult(BaseModel):
    """Validated output from the intent agent."""
    intent:     str   = Field(description="Intent enum value")
    confidence: float = Field(ge=0.0, le=1.0)
    slots:      dict  = Field(default_factory=dict)
    missing_slots: list[str] = Field(default_factory=list)
    follow_up:  str | None   = None

    @field_validator("intent")
    @classmethod
    def validate_intent(cls, v: str) -> str:
        try:
            Intent(v)
        except ValueError:
            raise ValueError(
                f"'{v}' is not a valid Intent. "
                f"Valid values: {[i.value for i in Intent]}"
            )
        return v

    @field_validator("confidence")
    @classmethod
    def clamp_confidence(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))


# ── agent ─────────────────────────────────────────────────────────────────────

class IntentAgent:
    """
    Classifies user intent and extracts slot values from raw text.

    Designed to be instantiated once and reused for every message
    (singleton in main_graph.py).

    Usage:
        agent = IntentAgent()
        result = agent.classify("I need sick leave from 10 to 12 April", role="IT")
        # result.intent       → "LEAVE_SUBMIT"
        # result.slots        → {"from_date": "2026-04-10", "to_date": "2026-04-12",
        #                         "leave_type": "Sick"}
        # result.missing_slots → ["leave_type"]   ← if not extracted
        # result.follow_up    → "What type of leave? (Casual/Sick/Annual/Emergency/Other)"
    """

    def __init__(self) -> None:
        self._llm         = get_llm(temperature=TEMPERATURE)
        self._prompt_yaml = self._load_prompt()
        self._system_text = self._build_system()
        logger.info(f"IntentAgent ready — model={Config.GROQ_MODEL}")

    # ── public ────────────────────────────────────────────────────────────────

    def classify(self, message: str, role: str) -> IntentResult:
        """
        Classify a user message into an IntentResult.

        Args:
            message: Raw user input text.
            role:    User's system role (DBA / HR / Finance / IT / Other).

        Returns:
            IntentResult with intent, confidence, slots, missing_slots, follow_up.
            Never raises — falls back to GENERAL_QUERY on persistent failure.
        """
        # Fast-path heuristic: explicit extraction requests should not be misrouted
        # into HR_SCORE_WITHOUT_JD when user asks for structured sections only.
        if role in ("HR", "DBA"):
            msg_l = message.lower()
            extract_signals = (
                "section wise", "section-wise", "structured resume", "structured text",
                "extract resume", "extract cv", "parse resume", "resume sections",
            )
            if any(s in msg_l for s in extract_signals):
                return IntentResult(
                    intent=Intent.HR_EXTRACT_RESUME.value,
                    confidence=0.95,
                    slots={"resume_input_type": "pdf_single"},
                    missing_slots=[],
                    follow_up=None,
                )

        today   = date.today().isoformat()
        user_msg = self._build_user_message(message, role, today)
        system   = self._system_text.replace("{today}", today)

        last_error: str | None = None

        for attempt in range(1, MAX_RETRIES + 2):
            full_user = user_msg
            if last_error:
                full_user += (
                    f"\n\nYour previous response failed validation.\n"
                    f"Error: {last_error}\n"
                    f"Return ONLY the corrected JSON object."
                )

            try:
                response = self._llm.invoke([
                    SystemMessage(content=system),
                    HumanMessage(content=full_user),
                ])
                raw  = self._extract_json(response.content)
                result = IntentResult(**raw)

                # post-process: cross-check missing_slots against schema
                result = self._reconcile_slots(result)

                logger.info(
                    f"Intent classified: {result.intent} "
                    f"(conf={result.confidence:.2f}, "
                    f"missing={result.missing_slots})"
                )
                return result

            except Exception as exc:
                last_error = str(exc)[:200]
                logger.warning(f"IntentAgent attempt {attempt} failed: {last_error}")

        # fallback — never crash the chat
        logger.error("IntentAgent exhausted retries — falling back to GENERAL_QUERY")
        return IntentResult(
            intent="GENERAL_QUERY",
            confidence=0.3,
            slots={},
            missing_slots=[],
            follow_up=None,
        )

    # ── private ───────────────────────────────────────────────────────────────

    def _load_prompt(self) -> dict:
        with open(PROMPT_PATH, encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _build_system(self) -> str:
        p = self._prompt_yaml
        return "\n\n".join([
            p["role"].strip(),
            p["task"].strip(),
            p["intents"].strip(),
            p["output_format"].strip(),
            p["constraints"].strip(),
        ])

    @staticmethod
    def _build_user_message(message: str, role: str, today: str) -> str:
        return (
            f"Today's date: {today}\n"
            f"User role: {role}\n"
            f"User message: {message}\n\n"
            f"Classify the intent and extract slots."
        )

    @staticmethod
    def _extract_json(content: str) -> dict:
        text = content.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fenced:
            return json.loads(fenced.group(1))
        brace = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if brace:
            return json.loads(brace.group(0))
        raise ValueError(f"No JSON found in response: {text[:200]!r}")

    @staticmethod
    def _reconcile_slots(result: IntentResult) -> IntentResult:
        """
        Ensure missing_slots is consistent with the schema —
        catches cases where the LLM filled missing_slots incorrectly.
        """
        try:
            intent = Intent(result.intent)
        except ValueError:
            return result

        schema   = SLOT_SCHEMAS.get(intent, {})
        required = schema.get("required", [])
        # A slot counts as filled only when its value is a non-empty, non-None string.
        filled = {
            k for k, v in result.slots.items()
            if v is not None and str(v).strip() != ""
        }
        actual_missing = [s for s in required if s not in filled]

        # override whatever the LLM said — trust schema
        result.missing_slots = actual_missing

        # if LLM gave no follow_up but slots are missing, generate one
        if actual_missing and not result.follow_up:
            result.follow_up = _default_follow_up(actual_missing[0])

        # clear follow_up if nothing is missing
        if not actual_missing:
            result.follow_up = None

        return result


# ── follow-up templates ───────────────────────────────────────────────────────

_FOLLOW_UP_TEMPLATES: dict[str, str] = {
    "from_date":              "What date would you like the leave to start? (DD Month YYYY)",
    "to_date":                "What date will the leave end? (DD Month YYYY)",
    "leave_type":             "What type of leave? (Casual / Sick / Annual / Emergency / Other)",
    "leave_id":               "Which leave request ID would you like to action? (e.g. #12)",
    "employee_name_or_pin":   "Which employee? Please provide their name or PIN.",
    "jd_input_type":          "How would you like to provide the Job Description? "
                              "(paste text / upload a single PDF / upload multiple PDFs)",
    "resume_input_type":      "How are you providing the resumes? "
                              "(single PDF / multiple PDFs)",
    "candidate_name_or_id":   "Which candidate? Please provide their name or ID.",
    "report_type":            "What type of report? (expense / payroll / budget / summary)",
    "query_subject":          "What financial data would you like to query?",
    "payroll_action":         "Would you like to view or generate payroll?",
    "action":                 "Should I activate or deactivate this account?",
}


def _default_follow_up(slot: str) -> str:
    return _FOLLOW_UP_TEMPLATES.get(
        slot,
        f"Could you please provide the {slot.replace('_', ' ')}?",
    )
