"""
Resume Extractor Agent

A tool-calling agent (ReAct pattern) that extracts structured data from resumes.
The LLM drives the extraction loop — calling section-specific tools, reasoning
about ambiguous headings, detecting anomalies, and validating completeness.

5 canonical sections (aligned with Weight Assignment Agent keys):
    basic_info      — name, email, phone, location, linkedin, github, portfolio[]
    education       — degrees[], certifications[], courses[], publications[]
    experience      — jobs[] (with type), projects[]
    skills          — technical[], tools[], soft[], languages[]
    self_evaluation — verbatim objective/summary text + heading_found

Agentic behaviours:
    - Employment gap detection (>6 months between jobs flagged)
    - Anomaly flagging (years experience vs graduation year)
    - Skill normalisation (Python/python3 → Python)
    - Duplicate candidate detection (DB query before storing)
    - Completeness scoring (grounded 100-point rubric)
    - Section heading inference (reasons about non-standard headings)

Entry points:
    agent.run(file_path, user_id)        — single resume
    agent.run_batch(file_paths, user_id) — multiple resumes

Output:
    data/extracted_resumes/<domain>/<role>/<name>.json
    candidates DB table (upsert by email or source_file)

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from src.db.database import db as _global_db
from src.db.database import DatabaseManager
from src.llm import get_llm
from src.utils.config import Config
from src.utils.document_parser import extract_text_from_file
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Max times the LLM can call tools before we force a stop.
# 12 allows the full 7-tool sequence plus up to 5 re-calls if validation
# flags gaps (e.g. re-extract skills after normalisation issues).
MAX_TOOL_ITERATIONS = 12

# Near-deterministic — resume extraction should be consistent across runs.
TEMPERATURE = 0.1

# Where extracted JSON files are saved, mirroring the source folder structure.
# e.g. data/extracted_resumes/Finance CVs/Assistant manager finance/Ali_Raza.json
EXTRACTED_DIR = Config.DATA_DIR.parent / "data" / "extracted_resumes"

# ── completeness rubric (100 points) ─────────────────────────────────────────
#
# Grounded definition of a "complete" resume for this system.
# Deliberately simple so it is fair to both fresh graduates (who may have
# only projects and no jobs) and senior candidates (who may skip self-eval).
#
#   name          15 pts  — most basic identifier
#   email         15 pts  — primary contact method
#   phone         10 pts  — secondary contact
#   linkedin/portfolio 10 — at least one online presence
#   ≥1 degree     20 pts  — educational credential
#   ≥1 job OR project 20  — experience of any kind (fair to both levels)
#   ≥1 technical skill 10 — at least something in skills section
#
# Self-evaluation, certifications, publications, soft skills — NOT penalised.
# They add richness but a candidate without them is not "incomplete".

def _compute_completeness(sections: dict) -> float:
    score = 0.0
    bi = sections.get("basic_info", {})
    ed = sections.get("education", {})
    ex = sections.get("experience", {})
    sk = sections.get("skills", {})

    if bi.get("name"):                                       score += 15
    if bi.get("email"):                                      score += 15
    if bi.get("phone"):                                      score += 10
    if bi.get("linkedin") or bi.get("portfolio"):            score += 10
    if ed.get("degrees"):                                    score += 20
    if ex.get("jobs") or ex.get("projects"):                 score += 20
    if sk.get("technical"):                                  score += 10

    return round(score, 1)


# ── error helpers ─────────────────────────────────────────────────────────────

def _is_rate_limit(exc: Exception) -> bool:
    s = str(exc)
    return "429" in s or "rate_limit" in s.lower() or "rate limit" in s.lower()

def _is_tool_format_error(exc: Exception) -> bool:
    s = str(exc)
    return "tool call validation failed" in s or ("400" in s and "tool" in s)

def _extract_groq_wait_time(exc: Exception) -> float:
    m = re.search(r"try again in ([0-9.]+)s", str(exc))
    return float(m.group(1)) if m else 60.0


# ── result dataclass ──────────────────────────────────────────────────────────
# Returned by agent.run() and agent.run_batch(). Contains everything the
# resume_node needs to format a response for HR and update the DB/index.

@dataclass
class ExtractionResult:
    candidate_name:     str
    source_file:        str
    sections:           dict          # the 5 canonical sections
    flags:              list[str]     # anomalies / gaps detected
    completeness:       float         # 0.0–100.0
    confidence:         float         # 0.0–1.0
    confidence_level:   str           # very_low / low / medium / high
    response:           str           # natural language summary for HR
    json_path:          str           # path where JSON was saved
    candidate_id:       int | None    # DB row id
    latency_ms:         float = 0.0
    tools_called:       list[str] = field(default_factory=list)


# ── system prompt ─────────────────────────────────────────────────────────────
# Instructs the LLM on its role, the mandatory tool sequence, and the mapping
# rules (e.g. certifications → education, projects → experience). The LLM reads
# this once at the start of each run and uses it to reason about every tool call.

_SYSTEM_PROMPT = """You are a resume extraction agent for the Bahria University AI Center HR system.

Your job is to extract structured information from a resume into exactly 5 sections:
basic_info, education, experience, skills, self_evaluation.

You have 7 tools. Always follow this sequence:
1. parse_document        — get raw text from the file
2. extract_basic_info    — name, contacts, links
3. extract_education     — degrees, certifications, courses, publications
4. extract_experience    — jobs (with type), projects
5. extract_skills        — technical, tools, soft, languages
6. extract_self_evaluation — objective/summary paragraph
7. validate_extraction   — check completeness, detect anomalies, detect gaps

RULES:
- Always call all 7 tools in order before responding.
- After validate_extraction, if it flags missing sections or anomalies, you may
  re-call the relevant extract tool with additional context to improve the result.
- Certifications, courses, publications → education section.
- Projects, volunteer work, internships, freelance → experience section (with type field).
- References, hobbies, declarations → discard completely.
- For self_evaluation: find it regardless of heading (Objective, Summary, Profile, About Me,
  Career Statement, etc.). Record the actual heading name in heading_found.
- Normalise skills: merge duplicates (Python/python3 → Python).
- Infer skills from experience bullets when clearly implied (e.g. sprint planning → Agile).
  Mark inferred skills with an "inferred" note.

When done, give HR a concise summary: candidate name, completeness score, key sections
found, any flags raised. Be factual and direct."""


# ── section extraction prompts ────────────────────────────────────────────────
# Each tool calls the LLM with a focused prompt for one section only.
# Smaller, targeted prompts produce more accurate JSON than one giant extraction.
# The outer agent loop then reasons about all section results together in validate.

_BASIC_INFO_PROMPT = """Extract basic_info from this resume text. Return JSON only:
{{
  "name": "...",
  "email": "...",
  "phone": "...",
  "location": "...",
  "linkedin": "...",
  "github": "...",
  "portfolio": ["other URLs"]
}}
Use null for missing fields. Extract email even if embedded in a URL.

Resume text:
{text}"""

_EDUCATION_PROMPT = """Extract education from this resume text. Return JSON only:
{{
  "degrees": [
    {{
      "degree": "Bachelor of Science",
      "field": "Computer Science",
      "institution": "...",
      "year": "2022",
      "gpa": "3.5",
      "thesis_title": "Final year project or thesis title if mentioned under this degree"
    }}
  ],
  "certifications": [{{"name":"...","issuer":"...","year":"..."}}],
  "courses": ["Relevant course names"],
  "publications": [{{"title":"...","venue":"...","year":"..."}}]
}}
Map: Certifications → certifications[], Courses/Training → courses[],
Publications/Research Papers → publications[], FYP/Thesis → degrees[N].thesis_title.
Return empty arrays for missing sections, not null.

Resume text:
{text}"""

_EXPERIENCE_PROMPT = """Extract experience from this resume text. Return JSON only:
{{
  "jobs": [
    {{
      "title": "Software Engineer",
      "company": "Tech Corp",
      "start": "2022-01",
      "end": "Present",
      "type": "full-time",
      "bullets": ["Achievement or responsibility line"]
    }}
  ],
  "projects": [
    {{
      "name": "Project Name",
      "tech_stack": ["Python", "Django"],
      "description": "Brief description",
      "duration": "3 months",
      "context": "academic"
    }}
  ]
}}
Job types: full-time, part-time, internship, volunteer, freelance.
Map: Projects/Academic Projects → projects[]. Volunteer → jobs[] with type=volunteer.
Discard: References, Hobbies, Declarations.
Return empty arrays for missing, not null.

Resume text:
{text}"""

_SKILLS_PROMPT = """Extract skills from this resume text. Return JSON only:
{{
  "technical": ["Python", "SQL", "TensorFlow"],
  "tools": ["Git", "Docker", "Jira"],
  "soft": ["Leadership", "Communication"],
  "languages": ["English", "Urdu"]
}}
Rules:
- Normalise: Python/python3/python programming → Python.
- technical: programming languages, frameworks, ML libraries, algorithms.
- tools: software, platforms, DevOps tools, IDEs.
- soft: only if candidate explicitly lists them.
- languages: spoken/written human languages only.
- If a heading says "Languages" but lists programming languages → put in technical.
Return empty arrays for missing, not null.

Resume text:
{text}"""

_SELF_EVAL_PROMPT = """Extract the candidate's self-evaluation paragraph from this resume.
This is usually labeled: Objective, Career Objective, Summary, Professional Summary,
Profile, About Me, Personal Statement, Career Statement, Introduction.

Return JSON only:
{{
  "text": "The exact paragraph as written in the resume",
  "heading_found": "The actual heading used (e.g. Career Objective)"
}}
If no such section exists, return: {{"text": null, "heading_found": null}}

Resume text:
{text}"""

_VALIDATE_PROMPT = """You are reviewing an extracted resume. Check for:
1. Missing critical sections (no email, no degree, no experience/projects, no skills)
2. Employment gaps > 6 months between consecutive jobs
3. Anomalies: e.g. claims 10 years experience but graduated 2 years ago
4. Skill duplicates that were not normalised

Return JSON only:
{{
  "completeness_issues": ["list of missing fields"],
  "gaps": ["e.g. 18-month gap: Jul 2021 – Jan 2023"],
  "anomalies": ["e.g. Claims 10yr Python experience but graduated 2022"],
  "duplicate_skills": ["any duplicates found"],
  "recommendation": "accept | review | flag"
}}

Extracted sections:
{sections}"""


# ── agent class ───────────────────────────────────────────────────────────────

class ResumeExtractorAgent:
    """
    Tool-calling agent for resume extraction.
    The LLM drives the extraction loop autonomously.
    """

    def __init__(self, db_instance: DatabaseManager | None = None) -> None:
        self._db = db_instance or _global_db
        logger.info(
            f"ResumeExtractorAgent ready — model={Config.GROQ_MODEL}"
        )

    def run_from_text(
        self,
        text: str,
        source_name: str,
        user_id: int | None = None,
        domain: str | None = None,
        role_applied: str | None = None,
    ) -> ExtractionResult:
        """
        Extract structured sections from pre-parsed resume text (no file I/O).
        Used by semantic_extract_node when raw text is already available from
        parallel_extract_node — avoids reading the file a second time.
        """
        return self.run(
            file_path=source_name,
            user_id=user_id,
            domain=domain,
            role_applied=role_applied,
            pre_extracted_text=text,
        )

    def run(
        self,
        file_path: str | Path,
        user_id: int | None = None,
        domain: str | None = None,
        role_applied: str | None = None,
        pre_extracted_text: str | None = None,
    ) -> ExtractionResult:
        """
        Extract a single resume file. Returns ExtractionResult.

        Args:
            pre_extracted_text: if provided, skip file I/O and use this text directly.
                                 parse_document is excluded from the LLM's tool list.
        """
        file_path = Path(file_path)
        start = time.monotonic()

        # ── shared context ────────────────────────────────────────────────────
        _ctx: dict[str, Any] = {
            "tools_called":  [],
            "raw_text":      pre_extracted_text or None,
            "sections":      {},
            "validation":    {},
        }

        # ── tool definitions ──────────────────────────────────────────────────

        @tool
        def parse_document(file_path_str: str) -> str:
            """Parse a resume file (PDF, DOCX, or TXT) and return its raw text content."""
            _ctx["tools_called"].append("parse_document")
            try:
                text = extract_text_from_file(file_path_str)
                _ctx["raw_text"] = text
                preview = text[:200].replace("\n", " ")
                return f"Extracted {len(text)} characters.\nPreview: {preview}..."
            except Exception as e:
                return f"ERROR parsing file: {e}"

        @tool
        def extract_basic_info(resume_text: str = "") -> str:
            """Extract basic contact information: name, email, phone, location, linkedin, github, portfolio links. Pass the parsed resume text."""
            _ctx["tools_called"].append("extract_basic_info")
            text = (_ctx.get("raw_text") or resume_text or "")[:8000]
            llm = get_llm(temperature=0.0)
            prompt = _BASIC_INFO_PROMPT.format(text=text)
            result = llm.invoke(prompt).content
            try:
                data = json.loads(_extract_json(result))
                _ctx["sections"]["basic_info"] = data
                return json.dumps(data, ensure_ascii=False)
            except Exception:
                _ctx["sections"]["basic_info"] = {}
                return result

        @tool
        def extract_education(resume_text: str = "") -> str:
            """Extract education: degrees (with thesis), certifications, courses, publications. Pass the parsed resume text."""
            _ctx["tools_called"].append("extract_education")
            text = (_ctx.get("raw_text") or resume_text or "")[:8000]
            llm = get_llm(temperature=0.0)
            prompt = _EDUCATION_PROMPT.format(text=text)
            result = llm.invoke(prompt).content
            try:
                data = json.loads(_extract_json(result))
                _ctx["sections"]["education"] = data
                return json.dumps(data, ensure_ascii=False)
            except Exception:
                _ctx["sections"]["education"] = {}
                return result

        @tool
        def extract_experience(resume_text: str = "") -> str:
            """Extract work experience (jobs with type: full-time/part-time/internship/volunteer/freelance) and projects. Pass the parsed resume text."""
            _ctx["tools_called"].append("extract_experience")
            text = (_ctx.get("raw_text") or resume_text or "")[:8000]
            llm = get_llm(temperature=0.0)
            prompt = _EXPERIENCE_PROMPT.format(text=text)
            result = llm.invoke(prompt).content
            try:
                data = json.loads(_extract_json(result))
                _ctx["sections"]["experience"] = data
                return json.dumps(data, ensure_ascii=False)
            except Exception:
                _ctx["sections"]["experience"] = {}
                return result

        @tool
        def extract_skills(resume_text: str = "") -> str:
            """Extract and normalise skills: technical, tools, soft skills, spoken languages. Pass the parsed resume text."""
            _ctx["tools_called"].append("extract_skills")
            text = (_ctx.get("raw_text") or resume_text or "")[:8000]
            llm = get_llm(temperature=0.0)
            prompt = _SKILLS_PROMPT.format(text=text)
            result = llm.invoke(prompt).content
            try:
                data = json.loads(_extract_json(result))
                _ctx["sections"]["skills"] = data
                return json.dumps(data, ensure_ascii=False)
            except Exception:
                _ctx["sections"]["skills"] = {}
                return result

        @tool
        def extract_self_evaluation(resume_text: str = "") -> str:
            """Extract the candidate's self-evaluation paragraph (Objective, Summary, Profile, About Me, etc.). Pass the parsed resume text."""
            _ctx["tools_called"].append("extract_self_evaluation")
            text = (_ctx.get("raw_text") or resume_text or "")[:8000]
            llm = get_llm(temperature=0.0)
            prompt = _SELF_EVAL_PROMPT.format(text=text)
            result = llm.invoke(prompt).content
            try:
                data = json.loads(_extract_json(result))
                _ctx["sections"]["self_evaluation"] = data
                return json.dumps(data, ensure_ascii=False)
            except Exception:
                _ctx["sections"]["self_evaluation"] = {"text": None, "heading_found": None}
                return result

        @tool
        def validate_extraction(sections_json: str) -> str:
            """
            Validate the extracted sections. Checks for missing fields, employment
            gaps > 6 months, experience/graduation anomalies, and skill duplicates.
            Returns a validation report with flags and a recommendation.
            """
            _ctx["tools_called"].append("validate_extraction")
            llm = get_llm(temperature=0.0)
            prompt = _VALIDATE_PROMPT.format(sections=sections_json[:4000])
            result = llm.invoke(prompt).content
            try:
                data = json.loads(_extract_json(result))
                _ctx["validation"] = data
                return json.dumps(data, ensure_ascii=False)
            except Exception:
                _ctx["validation"] = {}
                return result

        # When text is pre-extracted, exclude parse_document — LLM gets 6 tools.
        # Otherwise the full 7-tool set is available including parse_document.
        section_tools = [
            extract_basic_info,
            extract_education,
            extract_experience,
            extract_skills,
            extract_self_evaluation,
            validate_extraction,
        ]
        tools = section_tools if pre_extracted_text else [parse_document] + section_tools

        llm_tools = get_llm(temperature=TEMPERATURE).bind_tools(tools)
        # Quick name→function lookup used when executing tool calls from the LLM.
        tool_map  = {t.name: t for t in tools}

        # ── initial messages ──────────────────────────────────────────────────
        if pre_extracted_text:
            human_content = (
                f"Resume text has been pre-loaded ({len(pre_extracted_text)} chars). "
                f"Candidate: {file_path.stem}\n"
                f"Domain: {domain or 'unknown'}\n"
                f"Role applied: {role_applied or 'unknown'}\n"
                "The text is already available — call extract_basic_info, extract_education, "
                "extract_experience, extract_skills, extract_self_evaluation, validate_extraction "
                "in order. Do NOT call parse_document."
            )
        else:
            human_content = (
                f"Extract the resume at: {file_path}\n"
                f"Domain: {domain or 'unknown'}\n"
                f"Role applied: {role_applied or 'unknown'}\n"
                "Please run through all 7 tools in order and give me a summary."
            )

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=human_content),
        ]

        # ── tool-calling loop ─────────────────────────────────────────────────
        iterations    = 0
        _rl_attempts  = 0
        _fmt_attempts = 0

        while iterations < MAX_TOOL_ITERATIONS:
            try:
                response = llm_tools.invoke(messages)
                _rl_attempts  = 0
                _fmt_attempts = 0
            except Exception as exc:
                if _is_rate_limit(exc) and _rl_attempts < 4:
                    wait = _extract_groq_wait_time(exc)
                    logger.warning(f"Groq rate-limit — waiting {wait:.0f}s (retry {_rl_attempts+1}/4)")
                    time.sleep(wait)
                    _rl_attempts += 1
                    continue
                elif _is_tool_format_error(exc) and _fmt_attempts < 2:
                    logger.warning(f"Tool format error — resetting messages (retry {_fmt_attempts+1}/2)")
                    messages = [messages[0], messages[1]]
                    _fmt_attempts += 1
                    continue
                elif _is_tool_format_error(exc):
                    logger.warning("Tool format error after retries — falling back to no-tools")
                    llm_plain = get_llm(temperature=TEMPERATURE)
                    response  = llm_plain.invoke(messages)
                    break
                else:
                    raise

            messages.append(response)

            if not response.tool_calls:
                break

            for tc in response.tool_calls:
                tool_fn = tool_map.get(tc["name"])
                if tool_fn is None:
                    tool_result = f"Unknown tool: {tc['name']}"
                else:
                    try:
                        tool_result = tool_fn.invoke(tc["args"])
                    except Exception as e:
                        tool_result = f"Tool error: {e}"
                messages.append(
                    ToolMessage(content=str(tool_result), tool_call_id=tc["id"])
                )

            iterations += 1

        # ── extract final response text ───────────────────────────────────────
        final_response = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                final_response = msg.content
                break

        # ── collect flags ─────────────────────────────────────────────────────
        # Flags come from validate_extraction (gaps, anomalies, missing fields)
        # plus the duplicate-detection check below. All flags are stored in the
        # DB and shown to HR in the response so they can review before acting.
        val   = _ctx.get("validation", {})
        flags = []
        flags.extend(val.get("gaps", []))
        flags.extend(val.get("anomalies", []))
        flags.extend(val.get("completeness_issues", []))

        # ── completeness ──────────────────────────────────────────────────────
        completeness = _compute_completeness(_ctx["sections"])

        # ── confidence ────────────────────────────────────────────────────────
        # Four signals weighted to reflect what "good extraction" looks like:
        #   S1 (0.35) tool coverage  — did the agent call all 7 tools?
        #   S2 (0.25) iteration depth — more iterations = more thorough reasoning
        #   S3 (0.25) completeness   — how populated is the final output?
        #   S4 (0.15) clean validate — no anomalies flagged by the validator
        tools_called = _ctx["tools_called"]
        # When text is pre-extracted, parse_document is excluded — 6 tools total.
        if pre_extracted_text:
            all_tools = {
                "extract_basic_info", "extract_education", "extract_experience",
                "extract_skills", "extract_self_evaluation", "validate_extraction",
            }
        else:
            all_tools = {
                "parse_document", "extract_basic_info", "extract_education",
                "extract_experience", "extract_skills", "extract_self_evaluation",
                "validate_extraction",
            }
        s1 = len(set(tools_called) & all_tools) / len(all_tools)  # tool coverage
        s2 = min(iterations / 7, 1.0)                         # iteration depth
        s3 = min(completeness / 100, 1.0)                     # completeness
        s4 = 1.0 if not val.get("anomalies") else 0.5         # clean validation

        confidence = round(0.35 * s1 + 0.25 * s2 + 0.25 * s3 + 0.15 * s4, 4)
        if confidence >= 0.80:   conf_level = "high"
        elif confidence >= 0.60: conf_level = "medium"
        elif confidence >= 0.40: conf_level = "low"
        else:                    conf_level = "very_low"

        # ── derive candidate name ─────────────────────────────────────────────
        bi   = _ctx["sections"].get("basic_info", {})
        name = bi.get("name") or file_path.stem.replace("_", " ")

        # ── check for duplicate in DB ─────────────────────────────────────────
        email     = bi.get("email")
        duplicate = None
        if email:
            duplicate = self._db.get_candidate_by_email(email)
        if duplicate:
            flags.append(
                f"Duplicate: candidate already on record (id={duplicate['id']}, "
                f"extracted {duplicate['extraction_timestamp']}). Record updated."
            )

        # ── save JSON ─────────────────────────────────────────────────────────
        json_path = _save_json(
            sections=_ctx["sections"],
            flags=flags,
            completeness=completeness,
            confidence=confidence,
            source_file=str(file_path),
            domain=domain,
            role_applied=role_applied,
        )

        # ── store in DB ───────────────────────────────────────────────────────
        cid = self._db.store_candidate(
            full_name           = name,
            source_file         = str(file_path),
            extracted_json_path = str(json_path),
            completeness_score  = completeness,
            email               = email,
            phone               = bi.get("phone"),
            linkedin            = bi.get("linkedin"),
            github              = bi.get("github"),
            domain              = domain,
            role_applied        = role_applied,
            flags               = flags,
            extracted_by        = user_id,
        )

        latency_ms = (time.monotonic() - start) * 1000
        logger.info(
            f"Resume extracted: {name} | completeness={completeness}% "
            f"conf={confidence:.3f}({conf_level}) flags={len(flags)}"
        )

        return ExtractionResult(
            candidate_name   = name,
            source_file      = str(file_path),
            sections         = _ctx["sections"],
            flags            = flags,
            completeness     = completeness,
            confidence       = confidence,
            confidence_level = conf_level,
            response         = final_response,
            json_path        = str(json_path),
            candidate_id     = cid,
            latency_ms       = round(latency_ms, 1),
            tools_called     = tools_called,
        )

    def run_batch(
        self,
        file_paths: list[str | Path],
        user_id: int | None = None,
        domain: str | None = None,
        role_applied: str | None = None,
        delay: float = 3.0,
    ) -> list[ExtractionResult]:
        """
        Extract multiple resumes in sequence.
        Adds `delay` seconds between each to avoid Groq rate limits.
        Skips files that raise errors and logs them.
        """
        results = []
        for i, fp in enumerate(file_paths):
            if i > 0:
                time.sleep(delay)
            try:
                r = self.run(fp, user_id=user_id, domain=domain, role_applied=role_applied)
                results.append(r)
                logger.info(f"Batch [{i+1}/{len(file_paths)}]: {r.candidate_name} done")
            except Exception as exc:
                logger.error(f"Batch [{i+1}/{len(file_paths)}]: {fp} FAILED — {exc}")
        return results


# ── helpers ───────────────────────────────────────────────────────────────────

def _extract_json(text: str) -> str:
    """Pull the first JSON object or array out of an LLM response string."""
    # Try to find ```json ... ``` block first
    m = re.search(r"```json\s*([\s\S]*?)```", text)
    if m:
        return m.group(1).strip()
    # Fallback: first { ... } block
    m = re.search(r"(\{[\s\S]*\})", text)
    if m:
        return m.group(1).strip()
    return text.strip()


def _save_json(
    sections: dict,
    flags: list[str],
    completeness: float,
    confidence: float,
    source_file: str,
    domain: str | None,
    role_applied: str | None,
) -> Path:
    """Save extracted resume to JSON file under data/extracted_resumes/."""
    from datetime import datetime

    src = Path(source_file)

    # Mirror source folder structure under extracted_resumes/
    try:
        resumes_root = next(
            p for p in src.parents
            if p.name in ("resumes", "extracted_resumes", "data")
        )
        rel = src.relative_to(resumes_root)
    except (StopIteration, ValueError):
        rel = Path(src.name)

    out_dir = EXTRACTED_DIR / rel.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = re.sub(r"[^\w\s-]", "", src.stem).strip().replace(" ", "_")
    out_path = out_dir / f"{stem}.json"

    payload = {
        "metadata": {
            "source_file":          source_file,
            "domain":               domain,
            "role_applied":         role_applied,
            "completeness":         completeness,
            "confidence":           confidence,
            "flags":                flags,
            "extraction_timestamp": datetime.now().isoformat(timespec="seconds"),
        },
        "sections": sections,
    }

    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.debug(f"Saved: {out_path}")
    return out_path


def _update_index(result: ExtractionResult, domain: str | None, role_applied: str | None) -> None:
    """Append/update entry in data/extracted_resumes/index.json."""
    index_path = EXTRACTED_DIR / "index.json"
    index: list[dict] = []
    if index_path.exists():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception:
            index = []

    # Remove existing entry for same source_file
    index = [e for e in index if e.get("source_file") != result.source_file]

    index.append({
        "candidate_id":     result.candidate_id,
        "candidate_name":   result.candidate_name,
        "source_file":      result.source_file,
        "json_path":        result.json_path,
        "domain":           domain,
        "role_applied":     role_applied,
        "completeness":     result.completeness,
        "confidence":       result.confidence,
        "flags_count":      len(result.flags),
        "extracted_at":     __import__("datetime").datetime.now().isoformat(timespec="seconds"),
    })

    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    index_path.write_text(
        json.dumps(index, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ── singleton ─────────────────────────────────────────────────────────────────

_agent_instance: ResumeExtractorAgent | None = None

def get_resume_extractor() -> ResumeExtractorAgent:
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = ResumeExtractorAgent()
    return _agent_instance
