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
3. Call Groq (llama-3.3-70b-versatile) to produce structured JSON output.
4. Parse the JSON response and validate it against WeightSchema.
5. On validation failure retry up to MAX_RETRIES times, forwarding the
   exact error message so the model can self-correct.
6. If all retries fail, attempt a normalization fallback (attempt 6) that
   clamps values to valid ranges and scales to sum to 10.0.

Confidence Scoring
------------------
Each result carries a confidence score (0.0–1.0) computed from four signals:
  S1 — retrieval quantity  (0.35 max): more relevant few-shots → higher
  S2 — attempts penalty    (0.25 max): succeeded on attempt 1 → full score
  S3 — retrieval distance  (0.25 max): closer L2 distance → higher
  S4 — contextual cohesion (0.15 max): few-shots sharing domain/seniority

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
Supervisor: Dr. Sumaira Kausar
University: Bahria University Islamabad
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import ValidationError

from src.llm.groq_client import get_llm, ping_llm
from src.schemas.weight_schema import WeightSchema
from src.utils.config import Config
from src.utils.logger import get_logger
from src.vector_store.chroma_manager import ChromaManager, FewShotExample

logger = get_logger(__name__)


def _extract_groq_wait_time(error_str: str) -> float:
    """Parse Groq rate-limit error and return seconds to wait."""
    # "Please try again in 15m55.584s"
    m = re.search(r"try again in (\d+)m([\d.]+)s", error_str)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    # "Please try again in 45.3s"
    m = re.search(r"try again in ([\d.]+)s", error_str)
    if m:
        return float(m.group(1))
    return 65.0   # conservative default


def _is_rate_limit(exc: Exception) -> bool:
    s = str(exc).lower()
    return "rate_limit" in s or "429" in s or "rate limit" in s


def _is_tool_format_error(exc: Exception) -> bool:
    """Groq BadRequestError when model generates tool call in wrong format."""
    s = str(exc).lower()
    return "tool call validation failed" in s or ("400" in s and "tool" in s)


# ── constants ──────────────────────────────────────────────────────────────
MAX_TOOL_ITERATIONS = 8    # max LLM turns in the tool-calling loop
TEMPERATURE         = 0.0  # deterministic — weight assignment must be consistent
SYSTEM_PROMPT_PATH  = (
    Path(__file__).resolve().parent.parent
    / "prompts" / "weight_assignment" / "system_prompt.yaml"
)

# Appended to the system message to instruct the LLM on tool usage
_TOOL_INSTRUCTIONS = """

TOOL USAGE PROTOCOL:
You have two tools available. Use them in order:

1. FIRST — call `retrieve_similar_jds` with the full job description text.
   This fetches annotated examples from the knowledge base for calibration.

2. THEN — call `validate_weights` with your proposed weights as five separate float arguments:
     basic_info, skills, experience, education, self_evaluation
   The tool will tell you if the weights are valid or return the specific error.
   If invalid, read the error carefully, fix the values, and call validate_weights again.
   You may call validate_weights multiple times until it returns VALID.

3. Once validate_weights returns VALID, you are DONE. Do not produce any further output.

IMPORTANT: You MUST call retrieve_similar_jds before proposing any weights.
           You MUST call validate_weights before finishing."""

# ── confidence scoring tables ──────────────────────────────────────────────
_RETRIEVAL_SCORE: dict[int, float] = {0: 0.00, 1: 0.15, 2: 0.25, 3: 0.35}
_ATTEMPTS_SCORE:  dict[int, float] = {1: 0.25, 2: 0.20, 3: 0.15, 4: 0.10, 5: 0.05}

_CONFIDENCE_BANDS = [
    (0.85, "very_high"),
    (0.70, "high"),
    (0.50, "medium"),
    (0.30, "low"),
    (0.00, "very_low"),
]

# valid ranges per section — used for normalization fallback
_WEIGHT_RANGES: dict[str, tuple[float, float]] = {
    "basic_info":      (0.5, 1.5),
    "skills":          (2.0, 4.0),
    "experience":      (2.0, 5.0),
    "education":       (1.0, 3.0),
    "self_evaluation": (0.5, 1.5),
}
_SECTIONS = list(_WEIGHT_RANGES.keys())


# ── result dataclass ────────────────────────────────────────────────────────
@dataclass
class WeightAssignResult:
    """Structured output from the Weight Assign Agent."""
    weights:          WeightSchema
    few_shots_used:   int
    attempts:         int
    latency_ms:       float
    few_shot_ids:     list[str] = field(default_factory=list)
    confidence:       float     = 0.0
    confidence_level: str       = "unknown"
    normalized:       bool      = False   # True when normalization fallback was used

    def to_dict(self) -> dict:
        return {
            "weights":          self.weights.to_dict(),
            "few_shots_used":   self.few_shots_used,
            "attempts":         self.attempts,
            "latency_ms":       round(self.latency_ms, 1),
            "few_shot_ids":     self.few_shot_ids,
            "confidence":       round(self.confidence, 4),
            "confidence_level": self.confidence_level,
            "normalized":       self.normalized,
        }

    def __str__(self) -> str:
        w = self.weights
        norm_tag = "  [NORMALIZED FALLBACK]" if self.normalized else ""
        lines = [
            "+- Weight Assignment Result " + "-" * 38,
            f"|  basic_info      : {w.basic_info}",
            f"|  skills          : {w.skills}",
            f"|  experience      : {w.experience}",
            f"|  education       : {w.education}",
            f"|  self_evaluation : {w.self_evaluation}",
            f"|  -- total ------- {sum(w.to_dict().values()):.1f}",
            f"|  confidence      : {self.confidence:.3f}  ({self.confidence_level}){norm_tag}",
            f"|  few-shots used  : {self.few_shots_used}  {self.few_shot_ids}",
            f"|  attempts        : {self.attempts}",
            f"|  latency         : {self.latency_ms:.0f} ms",
            "+" + "-" * 64,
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
        self._llm      = get_llm(temperature=TEMPERATURE)
        self._chroma   = ChromaManager()
        self._prompt   = self._load_prompt_yaml()
        self._system   = self._build_system_message()
        # Connectivity check — logs "LLM ready" or error on startup
        ping_llm()
        logger.info(
            f"WeightAssignAgent ready — model={Config.GROQ_MODEL} "
            f"temp={TEMPERATURE} tool_calling=True"
        )

    # ── public ──────────────────────────────────────────────────────────────

    def run(self, jd_text: str, retrieval_threshold: float | None = None) -> WeightAssignResult:
        """
        Assign weights for a single job description.

        Args:
            jd_text: Raw job description text (any length).
            retrieval_threshold: Override L2 distance threshold for few-shot
                retrieval. Pass 0.0 to force zero-shot (no examples retrieved).
                Defaults to Config.RELEVANCE_THRESHOLD.

        Returns:
            WeightAssignResult with validated WeightSchema.

        Raises:
            RuntimeError: If all retry attempts are exhausted.
        """
        if not jd_text or not jd_text.strip():
            raise ValueError("jd_text must not be empty")

        start = time.monotonic()
        logger.info("WeightAssignAgent.run() — starting (tool-calling mode)")

        threshold_used = (
            retrieval_threshold
            if retrieval_threshold is not None
            else Config.RELEVANCE_THRESHOLD
        )

        # ── shared state written by tools during the loop ──────────────────────
        _ctx: dict[str, Any] = {
            "few_shots":       [],    # FewShotExample list written by retrieve tool
            "validate_calls":  0,     # incremented by each validate_weights call
            "last_raw":        None,  # last dict passed to validate (for fallback)
            "valid_weights":   None,  # WeightSchema set when validation passes
            "retrieval_threshold": retrieval_threshold,
        }

        # ── tool definitions (closures over _ctx and self._chroma) ────────────

        @tool
        def retrieve_similar_jds(jd_text: str) -> str:
            """
            Retrieve semantically similar annotated job descriptions from the
            knowledge base. Returns formatted calibration examples with their
            weights and reasoning. Call this FIRST before assigning any weights.
            """
            examples = self._chroma.retrieve_similar_jds(
                jd_text, n=3, threshold=_ctx["retrieval_threshold"]
            )
            _ctx["few_shots"] = examples
            logger.info(
                f"Tool: retrieve_similar_jds — {len(examples)} examples "
                f"(ids: {[e.jd_id for e in examples]})"
            )
            if not examples:
                return (
                    "No similar examples found in knowledge base.\n"
                    "Apply the rubric and company policy directly.\n"
                    "Valid ranges: basic_info [0.5-1.5], skills [2.0-4.0], "
                    "experience [2.0-5.0], education [1.0-3.0], self_evaluation [0.5-1.5].\n"
                    "Weights must sum to exactly 10.0."
                )
            lines = [f"Retrieved {len(examples)} calibration examples:\n"]
            for i, ex in enumerate(examples, 1):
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

        @tool
        def validate_weights(
            basic_info: float,
            skills: float,
            experience: float,
            education: float,
            self_evaluation: float,
        ) -> str:
            """
            Validate proposed weights against all constraints:
              - Each value must be within its allowed range
              - All five values must sum to exactly 10.0

            Args:
                basic_info:      weight for basic_info section      (allowed: 0.5–1.5)
                skills:          weight for skills section           (allowed: 2.0–4.0)
                experience:      weight for experience section       (allowed: 2.0–5.0)
                education:       weight for education section        (allowed: 1.0–3.0)
                self_evaluation: weight for self_evaluation section  (allowed: 0.5–1.5)

            Returns:
                "VALID: ..." if constraints are satisfied.
                "INVALID: <reason>" with the specific error if not.
            """
            _ctx["validate_calls"] += 1
            try:
                raw = {
                    "basic_info":      float(basic_info),
                    "skills":          float(skills),
                    "experience":      float(experience),
                    "education":       float(education),
                    "self_evaluation": float(self_evaluation),
                }
                _ctx["last_raw"] = raw
                weights = WeightSchema(**raw)
                _ctx["valid_weights"] = weights
                actual_sum = sum(raw.values())
                logger.info(
                    f"Tool: validate_weights — VALID on call {_ctx['validate_calls']} "
                    f"sum={actual_sum:.2f}"
                )
                return (
                    f"VALID: weights are correct. "
                    f"Sum={actual_sum:.2f}. You are done."
                )
            except (ValidationError, ValueError, TypeError) as exc:
                actual_sum = sum(_ctx["last_raw"].values()) if _ctx["last_raw"] else "?"
                logger.warning(f"Tool: validate_weights — validation error call {_ctx['validate_calls']}")
                return (
                    f"INVALID: {exc}\n"
                    f"Your values summed to {actual_sum}. "
                    f"Adjust values so they sum to exactly 10.0 within allowed ranges: "
                    f"basic_info [0.5-1.5], skills [2.0-4.0], experience [2.0-5.0], "
                    f"education [1.0-3.0], self_evaluation [0.5-1.5]."
                )

        # ── bind tools to LLM ─────────────────────────────────────────────────
        tools     = [retrieve_similar_jds, validate_weights]
        tool_map  = {t.name: t for t in tools}
        llm_tools = self._llm.bind_tools(tools)

        messages: list = [
            SystemMessage(content=self._system + _TOOL_INSTRUCTIONS),
            HumanMessage(
                content=f"Assign weights for this job description:\n\n{jd_text.strip()}"
            ),
        ]

        # ── tool-calling loop ─────────────────────────────────────────────────
        for iteration in range(1, MAX_TOOL_ITERATIONS + 1):
            logger.debug(f"Tool loop iteration {iteration}/{MAX_TOOL_ITERATIONS}")
            # Retry up to 4 times on Groq rate-limit (TPM / TPD window)
            _rl_attempts = 0
            while True:
                try:
                    response = llm_tools.invoke(messages)
                    break
                except Exception as exc:
                    if _is_rate_limit(exc) and _rl_attempts < 4:
                        wait_s = _extract_groq_wait_time(str(exc)) + 10
                        logger.warning(
                            f"Groq rate-limit hit — waiting {wait_s:.0f}s "
                            f"(retry {_rl_attempts + 1}/4)"
                        )
                        time.sleep(wait_s)
                        _rl_attempts += 1
                    elif _is_tool_format_error(exc) and _rl_attempts < 2:
                        logger.warning(
                            f"WeightAgent: tool-format error (retry {_rl_attempts+1}/2): {exc}"
                        )
                        _rl_attempts += 1
                    else:
                        raise
            messages.append(response)

            # If no tool calls: LLM thinks it's done
            if not response.tool_calls:
                logger.debug("No tool calls in response — LLM considers task complete")
                break

            # Execute each tool call and append ToolMessage results
            for tc in response.tool_calls:
                name   = tc["name"]
                args   = tc["args"]
                fn     = tool_map.get(name)
                result = fn.invoke(args) if fn else f"Unknown tool: {name}"
                messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

                # Early exit once validation passes
                if name == "validate_weights" and str(result).startswith("VALID"):
                    logger.debug("Validation passed — exiting tool loop early")
                    break

            # Stop if we have valid weights
            if _ctx["valid_weights"] is not None:
                break

        # ── extract result ─────────────────────────────────────────────────────
        weights = _ctx["valid_weights"]

        # If LLM never called validate_weights but returned JSON in final message, try it
        if weights is None and response.content:
            try:
                raw     = self._extract_json(response.content)
                weights = WeightSchema(**raw)
                _ctx["last_raw"] = raw
                logger.info("Extracted valid weights from final LLM message text")
            except Exception:
                pass

        # Normalization fallback if still no valid weights
        if weights is None and _ctx["last_raw"]:
            try:
                norm_dict = self._normalize_weights(_ctx["last_raw"])
                weights   = WeightSchema(**norm_dict)
                logger.warning("Used normalization fallback — tool loop did not produce valid weights")
                attempts_used = _ctx["validate_calls"] + 1
                confidence, confidence_level = self._compute_confidence(
                    _ctx["few_shots"], attempts_used + 5, threshold_used
                )
                return WeightAssignResult(
                    weights=weights,
                    few_shots_used=len(_ctx["few_shots"]),
                    attempts=attempts_used,
                    latency_ms=(time.monotonic() - start) * 1000,
                    few_shot_ids=[e.jd_id for e in _ctx["few_shots"]],
                    confidence=confidence,
                    confidence_level=confidence_level,
                    normalized=True,
                )
            except Exception as norm_exc:
                logger.error(f"Normalization fallback failed: {norm_exc}")

        if weights is None:
            raise RuntimeError(
                f"WeightAssignAgent tool loop failed after {MAX_TOOL_ITERATIONS} iterations. "
                f"validate_calls={_ctx['validate_calls']}"
            )

        # ── build result ───────────────────────────────────────────────────────
        latency    = (time.monotonic() - start) * 1000
        attempts   = max(1, _ctx["validate_calls"])
        confidence, confidence_level = self._compute_confidence(
            _ctx["few_shots"], attempts, threshold_used
        )
        logger.info(
            f"Weights assigned — skills={weights.skills} exp={weights.experience} "
            f"edu={weights.education} validate_calls={_ctx['validate_calls']} "
            f"confidence={confidence:.3f} latency={latency:.0f}ms"
        )
        return WeightAssignResult(
            weights=weights,
            few_shots_used=len(_ctx["few_shots"]),
            attempts=attempts,
            latency_ms=latency,
            few_shot_ids=[e.jd_id for e in _ctx["few_shots"]],
            confidence=confidence,
            confidence_level=confidence_level,
            normalized=False,
        )

    # ── private helpers ─────────────────────────────────────────────────────

    def _compute_confidence(
        self,
        few_shots: list[FewShotExample],
        attempts: int,
        threshold: float,
    ) -> tuple[float, str]:
        """
        Compute a 0.0–1.0 confidence score from four signals.

        S1 (0.35) — retrieval quantity: more high-quality few-shots → higher
        S2 (0.25) — attempts penalty:   succeeded first try → full score
        S3 (0.25) — retrieval distance: lower L2 distance → closer match
        S4 (0.15) — contextual cohesion: retrieved shots agree on domain/seniority
        """
        n = len(few_shots)

        # S1: retrieval quantity
        s1 = _RETRIEVAL_SCORE.get(n, 0.35)

        # S2: attempts penalty (attempt 6 = normalization fallback → minimum)
        s2 = _ATTEMPTS_SCORE.get(min(attempts, 5), 0.05)

        # S3: distance score (0.0 when no shots, or when avg_dist >= threshold)
        if n > 0 and threshold > 0:
            avg_dist = sum(e.distance for e in few_shots) / n
            s3 = max(0.0, 0.25 * (1.0 - avg_dist / threshold))
        else:
            s3 = 0.0

        # S4: contextual cohesion (domain + seniority agreement among few-shots)
        if n >= 2:
            domains     = [e.domain    for e in few_shots]
            seniorities = [e.seniority for e in few_shots]
            dom_top  = Counter(domains).most_common(1)[0][1]
            sen_top  = Counter(seniorities).most_common(1)[0][1]
            s4 = 0.10 * (dom_top / n) + 0.05 * (sen_top / n)
        elif n == 1:
            s4 = 0.10   # single shot — domain assumed relevant, seniority unknown
        else:
            s4 = 0.0

        confidence = round(min(1.0, s1 + s2 + s3 + s4), 4)

        level = "very_low"
        for threshold_val, label in _CONFIDENCE_BANDS:
            if confidence >= threshold_val:
                level = label
                break

        logger.debug(
            f"Confidence: {confidence:.4f} ({level}) "
            f"s1={s1:.3f} s2={s2:.3f} s3={s3:.3f} s4={s4:.3f}"
        )
        return confidence, level

    @staticmethod
    def _normalize_weights(raw: dict) -> dict:
        """
        Last-resort normalization fallback.

        1. Clamp each value to its valid range.
        2. Redistribute deficit/surplus proportionally using available headroom.
        3. Fix floating-point rounding drift on experience (widest range).

        Returns a dict suitable for WeightSchema(**result).
        """
        # Step 1: clamp
        clamped: dict[str, float] = {}
        for s in _SECTIONS:
            lo, hi = _WEIGHT_RANGES[s]
            val = float(raw.get(s, (lo + hi) / 2))
            clamped[s] = max(lo, min(hi, val))

        deficit = 10.0 - sum(clamped.values())

        if abs(deficit) < 0.01:
            # Already close — just fix rounding drift
            result = {s: round(v, 2) for s, v in clamped.items()}
            drift  = round(10.0 - sum(result.values()), 2)
            result["experience"] = round(result["experience"] + drift, 2)
            return result

        # Step 2: distribute deficit proportionally using available headroom
        if deficit > 0:
            headroom = {s: _WEIGHT_RANGES[s][1] - clamped[s] for s in _SECTIONS}
        else:
            headroom = {s: clamped[s] - _WEIGHT_RANGES[s][0] for s in _SECTIONS}

        total_headroom = sum(headroom.values())

        if total_headroom < abs(deficit):
            # Not enough room — use safe default weights
            logger.warning("Normalization: insufficient headroom; using default weights")
            return {
                "basic_info":      1.0,
                "skills":          3.0,
                "experience":      3.5,
                "education":       2.0,
                "self_evaluation": 0.5,
            }

        adjusted: dict[str, float] = {}
        for s in _SECTIONS:
            share = deficit * (headroom[s] / total_headroom) if total_headroom > 0 else 0
            adjusted[s] = round(clamped[s] + share, 2)

        # Fix rounding drift
        drift = round(10.0 - sum(adjusted.values()), 2)
        adjusted["experience"] = round(adjusted["experience"] + drift, 2)
        return adjusted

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

    # _build_user_message and _build_few_shot_block removed —
    # retrieval is now handled inside the retrieve_similar_jds tool in run()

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


# ── feedback loop helper ──────────────────────────────────────────────────────

def flush_weight_feedback(db=None, chroma: ChromaManager | None = None) -> int:
    """
    Write all unembedded HR weight-correction feedback to ChromaDB.

    Fetches rows from weight_feedback where embedded=0, adds each as a new
    few-shot document with human_validated=True, then marks the row embedded=1.

    Args:
        db:     DatabaseManager instance (defaults to the module singleton).
        chroma: ChromaManager instance (creates a new one if None).

    Returns:
        Number of documents written to ChromaDB.
    """
    from src.db.database import db as _default_db
    _db    = db    if db    is not None else _default_db
    _chroma = chroma if chroma is not None else ChromaManager()

    pending = _db.get_unembedded_feedback()
    if not pending:
        logger.info("flush_weight_feedback: no pending feedback to embed")
        return 0

    written = 0
    for row in pending:
        try:
            _chroma.add_feedback_document(
                jd_text=row["jd_text"],
                feedback_id=row["id"],
                corrected_weights=row["corrected_weights"],
                reasoning=row.get("correction_notes", ""),
            )
            _db.mark_feedback_embedded(row["id"])
            written += 1
            logger.info(f"Feedback id={row['id']} embedded (jd_ref={row['jd_ref']!r})")
        except Exception as exc:
            logger.error(f"Failed to embed feedback id={row['id']}: {exc}")

    logger.info(f"flush_weight_feedback: {written}/{len(pending)} documents embedded")
    return written
