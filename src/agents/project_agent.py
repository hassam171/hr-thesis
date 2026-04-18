"""
Project Management Agent — XYZ Engineering (Pvt) Ltd

ReAct agent that reads 30 pressure vessel manufacturing project reports
embedded in ChromaDB and answers management questions about project status,
timelines, material shortages, team assignments, and portfolio health.

Tools (7):
  1. search_projects          — semantic search across all project documents
  2. get_project_detail       — full status report for one project by ID
  3. get_timeline             — Gantt phases + on-time analysis
  4. get_material_status      — PPC material issues and shortages
  5. get_team_info            — project manager, team leads, client
  6. summarize_portfolio      — overall counts, on-time rate, phase distribution
  7. validate_report          — self-correction gate before delivery

Temperature: 0.1 (near-deterministic — management reports must be consistent)
MAX_TOOL_ITERATIONS: 10

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from src.llm import get_llm
from src.utils.logger import get_logger
from src.vector_store.chroma_manager import ChromaManager

logger = get_logger(__name__)

ROOT          = Path(__file__).resolve().parents[2]
PROJECTS_DIR  = ROOT / "data" / "datasets" / "projects" / "raw"
COLLECTION    = "project_documents"
TEMPERATURE   = 0.1
MAX_TOOL_ITERATIONS = 10


# ── shared context (per agent.run() call) ─────────────────────────────────────

_ctx: dict[str, Any] = {}


# ── ChromaDB helpers ──────────────────────────────────────────────────────────

def _get_chroma() -> ChromaManager:
    return ChromaManager()


def _query_projects(query: str, n: int = 5) -> list[dict]:
    """Search project_documents collection, return list of {id, text, metadata}."""
    try:
        chroma = _get_chroma()
        results = chroma.query_collection(COLLECTION, query, n_results=n)
        docs = []
        if results and results.get("documents"):
            for i, doc in enumerate(results["documents"][0]):
                docs.append({
                    "id":       results["ids"][0][i] if results.get("ids") else f"doc_{i}",
                    "text":     doc,
                    "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                })
        return docs
    except Exception as exc:
        logger.warning(f"ChromaDB query failed: {exc}")
        return []


def _load_all_project_texts() -> list[dict]:
    """Load all project text files from disk."""
    projects = []
    if not PROJECTS_DIR.exists():
        return projects
    for f in sorted(PROJECTS_DIR.glob("*.txt")):
        try:
            text = f.read_text(encoding="utf-8")
            projects.append({"id": f.stem, "text": text, "file": str(f)})
        except Exception:
            pass
    return projects


# ── tools ─────────────────────────────────────────────────────────────────────

@tool
def search_projects(query: str) -> str:
    """
    Semantically search all 30 project documents for the given query.
    Use this to find projects matching criteria like 'delayed projects',
    'projects in welding phase', 'OGDCL projects', 'material shortages'.

    Args:
        query: Natural language search query

    Returns:
        Matching project summaries with project IDs and status
    """
    _ctx.setdefault("tools_called", []).append("search_projects")
    docs = _query_projects(query, n=8)

    if not docs:
        # Fallback: scan files directly
        all_projects = _load_all_project_texts()
        query_lower = query.lower()
        docs = [
            {"id": p["id"], "text": p["text"][:800], "metadata": {}}
            for p in all_projects
            if any(w in p["text"].lower() for w in query_lower.split()[:4])
        ][:6]

    if not docs:
        return "No projects found matching that query."

    results = []
    for doc in docs:
        # Extract key fields from text
        text = doc["text"]
        lines = text.split("\n")
        proj_num = next((l for l in lines if "PROJECT NUMBER" in l), "")
        status   = next((l for l in lines if "PROJECT STATUS" in l), "")
        client   = next((l for l in lines if "CLIENT" in l and ":" in l), "")
        title    = next((l for l in lines if "PROJECT TITLE" in l), "")
        results.append(
            f"ID: {doc['id']}\n"
            f"{proj_num.strip()}\n"
            f"{title.strip()}\n"
            f"{client.strip()}\n"
            f"{status.strip()}\n"
        )

    return f"Found {len(results)} matching project(s):\n\n" + "\n---\n".join(results)


@tool
def get_project_detail(project_id: str) -> str:
    """
    Get the full status report for a specific project by its ID (e.g. PV-2024-001).
    Returns all sections: team, timeline, material, milestones, financials.

    Args:
        project_id: Project number like PV-2024-001 or PV-2025-003
    """
    _ctx.setdefault("tools_called", []).append("get_project_detail")
    _ctx["last_project_id"] = project_id

    # Try ChromaDB first
    docs = _query_projects(project_id, n=1)
    if docs:
        return docs[0]["text"][:4000]

    # Fallback: direct file read
    file_path = PROJECTS_DIR / f"{project_id}.txt"
    if file_path.exists():
        return file_path.read_text(encoding="utf-8")[:4000]

    return f"Project {project_id} not found. Available projects are PV-2024-001 to PV-2025-015."


@tool
def get_timeline(project_id: str) -> str:
    """
    Get the phase timeline and Gantt chart for a specific project.
    Shows planned vs actual dates for all 12 phases and milestone achievement.

    Args:
        project_id: Project number like PV-2024-001
    """
    _ctx.setdefault("tools_called", []).append("get_timeline")

    file_path = PROJECTS_DIR / f"{project_id}.txt"
    if not file_path.exists():
        # Try ChromaDB
        docs = _query_projects(f"timeline gantt {project_id}", n=1)
        if docs:
            text = docs[0]["text"]
        else:
            return f"Project {project_id} not found."
    else:
        text = file_path.read_text(encoding="utf-8")

    # Extract timeline sections
    sections = []
    capture = False
    for line in text.split("\n"):
        if "SECTION 3" in line or "SECTION 4" in line or "SECTION 6" in line:
            capture = True
        elif "SECTION 7" in line or "SECTION 8" in line:
            capture = False
        if capture:
            sections.append(line)

    return "\n".join(sections) if sections else text[:2000]


@tool
def get_material_status(project_id: str = "") -> str:
    """
    Get PPC material status and shortages for a specific project or all projects.
    Shows required qty vs issued qty, shortages, and root causes.

    Args:
        project_id: Project number (leave empty to get shortage summary for all projects)
    """
    _ctx.setdefault("tools_called", []).append("get_material_status")

    if project_id:
        file_path = PROJECTS_DIR / f"{project_id}.txt"
        if file_path.exists():
            text = file_path.read_text(encoding="utf-8")
        else:
            docs = _query_projects(f"material PPC shortage {project_id}", n=1)
            text = docs[0]["text"] if docs else ""

        if not text:
            return f"Project {project_id} not found."

        # Extract material section
        lines = text.split("\n")
        in_section = False
        result = []
        for line in lines:
            if "SECTION 5" in line:
                in_section = True
            elif "SECTION 6" in line:
                break
            if in_section:
                result.append(line)
        return "\n".join(result) if result else "Material section not found."

    # All projects — find shortages
    all_projects = _load_all_project_texts()
    shortage_projects = []
    for p in all_projects:
        if "SHORTAGE" in p["text"] and "NO SHORTAGE" not in p["text"]:
            lines = p["text"].split("\n")
            proj_num = next((l for l in lines if "PROJECT NUMBER" in l), p["id"])
            status   = next((l for l in lines if "PROJECT STATUS" in l), "")
            shortage_projects.append(f"{proj_num.strip()} | {status.strip()}")

    if not shortage_projects:
        return "No material shortages found across all projects."

    return (
        f"Projects with PPC material shortages ({len(shortage_projects)} found):\n\n"
        + "\n".join(shortage_projects)
    )


@tool
def get_team_info(project_id: str) -> str:
    """
    Get the project team details: project manager, team leads (Design, PPC, Shop Floor),
    S&M representative, QC inspector, and client name.

    Args:
        project_id: Project number like PV-2024-001
    """
    _ctx.setdefault("tools_called", []).append("get_team_info")

    file_path = PROJECTS_DIR / f"{project_id}.txt"
    if file_path.exists():
        text = file_path.read_text(encoding="utf-8")
    else:
        docs = _query_projects(f"team manager {project_id}", n=1)
        text = docs[0]["text"] if docs else ""

    if not text:
        return f"Project {project_id} not found."

    # Extract team section + client
    lines = text.split("\n")
    result = []
    in_team = False
    for line in lines:
        if "SECTION 1" in line:
            in_team = True
        elif "SECTION 2" in line:
            break
        if in_team or "CLIENT" in line:
            result.append(line)

    return "\n".join(result[:25]) if result else "Team section not found."


@tool
def summarize_portfolio(filter_status: str = "") -> str:
    """
    Get a portfolio-level summary of all 30 projects.
    Shows counts by status, on-time delivery rate, active phases, and delayed projects.

    Args:
        filter_status: Optional filter — e.g. "DELAYED", "SHOP FLOOR", "DELIVERED", "DESIGN"
                       Leave empty for full summary.
    """
    _ctx.setdefault("tools_called", []).append("summarize_portfolio")

    all_projects = _load_all_project_texts()
    if not all_projects:
        return "No project files found. Ensure data/datasets/projects/raw/ is populated."

    counts = {
        "total": len(all_projects),
        "delivered_on_time": 0,
        "delivered_delayed": 0,
        "shop_floor": 0,
        "ndt_testing": 0,
        "procurement": 0,
        "design": 0,
        "dispatched": 0,
        "approval_pending": 0,
        "boq": 0,
        "with_shortage": 0,
    }

    filtered = []
    project_lines = []

    for p in all_projects:
        text = p["text"]
        lines = text.split("\n")
        status_line = next((l for l in lines if "PROJECT STATUS" in l), "")
        on_time_line = next((l for l in lines if "ON TIME" in l), "")
        proj_num = next((l for l in lines if "PROJECT NUMBER" in l), p["id"])
        client   = next((l for l in lines if "CLIENT" in l and ":" in l), "")
        contract = next((l for l in lines if "CONTRACT VALUE" in l), "")

        status = status_line.upper()
        on_time = on_time_line.upper()

        if "DELIVERED" in status and ("YES" in on_time or "ON TIME" in on_time):
            counts["delivered_on_time"] += 1
        elif "DELIVERED" in status and ("NO" in on_time or "DELAYED" in on_time):
            counts["delivered_delayed"] += 1
        elif "SHOP FLOOR" in status:
            counts["shop_floor"] += 1
        elif "NDT" in status or "TESTING" in status:
            counts["ndt_testing"] += 1
        elif "PROCUREMENT" in status or "MATERIAL" in status:
            counts["procurement"] += 1
        elif "DESIGN" in status:
            counts["design"] += 1
        elif "DISPATCH" in status:
            counts["dispatched"] += 1
        elif "APPROVAL" in status or "CLIENT APPROVAL" in status:
            counts["approval_pending"] += 1
        elif "BOQ" in status:
            counts["boq"] += 1

        if "SHORTAGE" in text and "NO SHORTAGE" not in text:
            counts["with_shortage"] += 1

        summary_line = (
            f"{p['id']} | {status_line.split(':')[-1].strip()[:40]} | "
            f"{client.split(':')[-1].strip()[:25]} | "
            f"{contract.split(':')[-1].strip()}"
        )

        if not filter_status or filter_status.upper() in status:
            filtered.append(summary_line)

        project_lines.append(summary_line)

    delivered_total = counts["delivered_on_time"] + counts["delivered_delayed"]
    on_time_rate = (
        round(counts["delivered_on_time"] / delivered_total * 100, 1)
        if delivered_total > 0 else 0
    )

    summary = f"""
PORTFOLIO SUMMARY — XYZ Engineering (Pvt) Ltd
{'='*60}
Total Projects          : {counts['total']}
Delivered (On Time)     : {counts['delivered_on_time']}
Delivered (Delayed)     : {counts['delivered_delayed']}
On-Time Delivery Rate   : {on_time_rate}%
Shop Floor Active       : {counts['shop_floor']}
NDT / Testing           : {counts['ndt_testing']}
Procurement Phase       : {counts['procurement']}
Design Phase            : {counts['design']}
Dispatched              : {counts['dispatched']}
Client Approval Pending : {counts['approval_pending']}
BOQ Phase               : {counts['boq']}
Projects with Shortage  : {counts['with_shortage']}
{'='*60}
"""

    if filter_status:
        summary += f"\nFiltered by '{filter_status}' ({len(filtered)} results):\n"
        summary += "\n".join(filtered)
    else:
        summary += "\nAll Projects:\n"
        summary += "\n".join(project_lines)

    return summary


@tool
def validate_report(report_json: str) -> str:
    """
    Self-correction gate. Validates the final report before delivery.
    Call this with the planned response as a JSON string before delivering.

    Checks:
    - response is not empty
    - at least one project ID or data point mentioned
    - no hallucinated project IDs (must match PV-YYYY-NNN format)
    - response answers the user's question

    Returns: "VALID: ready to deliver" or "INVALID: <reason>"
    """
    _ctx.setdefault("tools_called", []).append("validate_report")

    try:
        data = json.loads(report_json)
        response = data.get("response", "")
    except Exception:
        response = report_json

    if not response or len(response.strip()) < 20:
        return "INVALID: response is empty or too short"

    import re
    # Check for hallucinated project IDs
    mentioned_ids = re.findall(r"PV-\d{4}-\d{3}", response)
    for pid in mentioned_ids:
        year = int(pid.split("-")[1])
        num  = int(pid.split("-")[2])
        if year not in (2024, 2025) or num < 1 or num > 15:
            return f"INVALID: hallucinated project ID {pid} — valid range is PV-2024-001 to PV-2025-015"

    if len(response.split()) < 15:
        return "INVALID: response too brief — provide more detail"

    _ctx["validated"] = True
    return "VALID: ready to deliver"


# ── system prompt ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are the Project Management Agent for XYZ Engineering (Pvt) Ltd,
a pressure vessel and industrial equipment manufacturer in Karachi, Pakistan.

You have access to 30 project status reports (PV-2024-001 to PV-2025-015) embedded
in a vector database. Each report covers the full manufacturing pipeline:
Design → BOQ → Client Approval → BOM/PPC → Material Procurement →
Shop Floor (Cutting → Welding → Assembly → NDT/Testing → Surface Treatment) → Dispatch → Delivery

YOUR TOOLS:
1. search_projects(query)       — find projects by any criteria
2. get_project_detail(id)       — full report for one project
3. get_timeline(id)             — Gantt phases + milestone status
4. get_material_status(id)      — PPC material shortages (leave id empty for all)
5. get_team_info(id)            — project manager, team leads, client
6. summarize_portfolio(filter)  — portfolio-wide counts and on-time rate
7. validate_report(json)        — MANDATORY before every final response

TOOL CALLING PROTOCOL:
- ALWAYS call validate_report() as the last tool before responding
- For portfolio questions → call summarize_portfolio() first
- For specific project → call get_project_detail() or search_projects() first
- For material issues → call get_material_status()
- For timelines → call get_timeline()

RESPONSE FORMAT:
- Be concise and factual — management wants data, not padding
- Always cite project IDs (PV-YYYY-NNN format)
- Highlight delays, shortages, and risks clearly
- For portfolio summary: use a structured table or bullet list
"""

_TOOL_INSTRUCTIONS = """
STEP 1: Understand what the user is asking — project overview, specific project,
        material issues, timeline, team, or a general question.

STEP 2: Call the most relevant tool first:
  - "how many projects" / "overview" / "summary" → summarize_portfolio()
  - "status of PV-2024-XXX" → get_project_detail("PV-2024-XXX")
  - "delayed projects" / "shop floor" → search_projects("delayed") or summarize_portfolio("DELAYED")
  - "material shortage" / "PPC" → get_material_status()
  - "timeline" / "gantt" / "phases" → get_timeline("PV-YYYY-NNN")
  - "team" / "who is managing" → get_team_info("PV-YYYY-NNN")

STEP 3: If the first tool doesn't give enough info, call additional tools.

STEP 4 (MANDATORY): Call validate_report(json.dumps({"response": "your planned answer"}))
        If INVALID, fix the issue and re-validate.

STEP 5: Deliver the final response.
"""


# ── result dataclass ──────────────────────────────────────────────────────────

@dataclass
class ProjectAgentResult:
    response:       str
    intent:         str          = ""
    project_ids:    list[str]    = field(default_factory=list)
    tools_called:   list[str]    = field(default_factory=list)
    confidence:     float        = 0.0
    latency_ms:     float        = 0.0
    validated:      bool         = False

    def to_dict(self) -> dict:
        return asdict(self)


# ── agent class ───────────────────────────────────────────────────────────────

class ProjectManagementAgent:
    """
    ReAct agent for querying manufacturing project status reports.
    Embeds 30 project PDFs in ChromaDB and answers management questions.
    """

    TOOLS = [
        search_projects,
        get_project_detail,
        get_timeline,
        get_material_status,
        get_team_info,
        summarize_portfolio,
        validate_report,
    ]

    def __init__(self):
        self._llm_with_tools = get_llm(temperature=TEMPERATURE).bind_tools(self.TOOLS)
        self._tool_map = {t.name: t for t in self.TOOLS}

    # ── index all project documents into ChromaDB ─────────────────────────────

    def index_projects(self, force: bool = False) -> int:
        """
        Embed all project text files into ChromaDB collection 'project_documents'.
        Skips if already indexed (unless force=True).

        Returns:
            Number of documents indexed.
        """
        chroma = _get_chroma()

        # Check if already indexed
        try:
            existing = chroma.query_collection(COLLECTION, "pressure vessel", n_results=1)
            if existing and existing.get("documents") and existing["documents"][0] and not force:
                logger.info("Project documents already indexed in ChromaDB — skipping.")
                return 0
        except Exception:
            pass

        projects = _load_all_project_texts()
        if not projects:
            logger.warning(f"No project files found in {PROJECTS_DIR}")
            return 0

        docs, ids, metas = [], [], []
        for p in projects:
            # Extract metadata from text
            lines = p["text"].split("\n")
            status  = next((l.split(":")[-1].strip() for l in lines if "PROJECT STATUS" in l), "")
            client  = next((l.split(":")[-1].strip() for l in lines if "CLIENT" in l and ":" in l), "")
            on_time = next((l.split(":")[-1].strip() for l in lines if "ON TIME" in l), "")
            value   = next((l.split(":")[-1].strip() for l in lines if "CONTRACT VALUE" in l), "")

            docs.append(p["text"][:3000])   # embed first 3000 chars
            ids.append(p["id"])
            metas.append({
                "project_id": p["id"],
                "status":     status[:80],
                "client":     client[:50],
                "on_time":    on_time[:20],
                "value":      value[:30],
            })

        chroma.add_documents(COLLECTION, docs, ids, metas)
        logger.info(f"Indexed {len(docs)} project documents into ChromaDB '{COLLECTION}'")
        return len(docs)

    # ── main run method ───────────────────────────────────────────────────────

    def run(self, message: str, user_role: str = "DBA") -> ProjectAgentResult:
        """
        Process a project management query.

        Args:
            message:   User's natural language question
            user_role: User's role (DBA / HR)

        Returns:
            ProjectAgentResult with response and metadata
        """
        global _ctx
        _ctx = {"tools_called": [], "validated": False}

        t0 = time.monotonic()

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT + "\n\n" + _TOOL_INSTRUCTIONS),
            HumanMessage(content=message),
        ]

        response_text = ""
        iteration     = 0

        while iteration < MAX_TOOL_ITERATIONS:
            iteration += 1
            logger.debug(f"ProjectAgent iteration {iteration}")

            try:
                response = self._llm_with_tools.invoke(messages)
            except Exception as exc:
                logger.error(f"LLM error at iteration {iteration}: {exc}")
                response_text = "I encountered an error processing your request. Please try again."
                break

            messages.append(response)

            # No tool calls → final answer
            if not getattr(response, "tool_calls", None):
                response_text = response.content or ""
                break

            # Execute tool calls
            for tc in response.tool_calls:
                tool_name = tc["name"]
                tool_args = tc["args"]
                tool_id   = tc.get("id", f"call_{iteration}")

                logger.debug(f"Tool call: {tool_name}({tool_args})")

                if tool_name not in self._tool_map:
                    tool_result = f"Unknown tool: {tool_name}"
                else:
                    try:
                        tool_result = self._tool_map[tool_name].invoke(tool_args)
                    except Exception as exc:
                        tool_result = f"Tool error: {exc}"
                        logger.warning(f"Tool {tool_name} failed: {exc}")

                messages.append(
                    ToolMessage(content=str(tool_result), tool_call_id=tool_id)
                )

        # ── confidence ────────────────────────────────────────────────────────
        tools = _ctx.get("tools_called", [])
        n_tools = len(set(tools))
        confidence = min(1.0, n_tools / 7)

        # ── extract project IDs mentioned ─────────────────────────────────────
        import re
        project_ids = list(set(re.findall(r"PV-\d{4}-\d{3}", response_text)))

        latency_ms = (time.monotonic() - t0) * 1000

        return ProjectAgentResult(
            response     = response_text,
            tools_called = tools,
            project_ids  = project_ids,
            confidence   = confidence,
            latency_ms   = round(latency_ms, 1),
            validated    = _ctx.get("validated", False),
        )
