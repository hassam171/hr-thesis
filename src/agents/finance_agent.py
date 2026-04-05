"""
Finance Agent — Tool-Calling Architecture

A true LLM-driven agent for all finance-related tasks. The LLM autonomously
decides which tools to call, in what order, based on context — it never
follows a hard-coded Python dispatch sequence.

Capabilities
------------
- View salary overview: all employees or by department
- View single employee salary details
- Run payroll for a given month (with budget awareness check)
- View historical payroll records
- Give salary increment to an employee (with before/after comparison)
- Query department budget allocation vs amount spent
- Identify which months have already been processed

Tool-Calling Loop
-----------------
The agent runs up to MAX_TOOL_ITERATIONS iterations. In each iteration the
LLM receives accumulated messages (system + user + tool results) and decides
which tool(s) to call next. The loop exits when the LLM produces a message
with no tool calls (task complete) or when max iterations is hit.

Confidence Scoring
------------------
After the tool loop, confidence (0.0-1.0) is computed from four signals:
  S1  Tool coverage   (0.30): relevant data-gathering tools called before acting
  S2  Attempts        (0.25): clean first-pass vs extra iterations needed
  S3  Context richness(0.25): how many distinct DB facts gathered
  S4  Analysis depth  (0.20): checked budget before payroll / salary before increment

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
University: Bahria University Islamabad
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from src.db.database import DatabaseManager, db as _global_db
from src.llm.groq_client import get_llm
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── constants ─────────────────────────────────────────────────────────────────
MAX_TOOL_ITERATIONS = 8
TEMPERATURE         = 0.1   # finance is mostly deterministic

# ── confidence scoring ────────────────────────────────────────────────────────
_COVERAGE_SCORE: dict[int, float] = {0: 0.00, 1: 0.10, 2: 0.20, 3: 0.30}
_ATTEMPTS_SCORE: dict[int, float] = {1: 0.25, 2: 0.20, 3: 0.15, 4: 0.10, 5: 0.05}

_CONFIDENCE_BANDS = [
    (0.85, "very_high"),
    (0.70, "high"),
    (0.50, "medium"),
    (0.30, "low"),
    (0.00, "very_low"),
]

_TOOL_INSTRUCTIONS = """

TOOL USAGE PROTOCOL:
You are a finance management agent with access to HR financial tools. Follow these rules:

FOR SALARY QUERIES (single employee):
1. Call get_employee_salary(name_or_pin) — pass the employee's name or PIN directly.
2. Present the complete salary breakdown.

FOR SALARY OVERVIEW (all employees):
1. Call get_all_salaries(department) — pass department name or empty string for all.
2. Summarise by department with totals.

FOR RUNNING PAYROLL:
1. ALWAYS call get_processed_months() first — never re-run a processed month without warning.
2. Call get_budget_status(department) to verify headroom before processing.
3. If budget is sufficient, call run_payroll(month).
4. Report the result with totals.

FOR VIEWING PAYROLL HISTORY:
1. Call get_processed_months() to list available months.
2. Call get_payroll_history(month) for the specific month requested.

FOR SALARY INCREMENT:
1. Call get_employee_salary(name_or_pin) to show the current salary to the user.
2. Call give_increment(name_or_pin, percent) to apply the increment.
3. Always show before/after comparison in your response.

FOR BUDGET QUERIES:
1. Call get_budget_status(department) — pass department name or empty string for all.
2. Highlight any departments at or above 80% utilisation (⚠️ warning).

GENERAL RULES:
- Always gather context (check existing data) before making any changes.
- For DBA and Finance roles only — do not process payroll for unauthorised roles.
- Present monetary values in Pakistani Rupees (Rs) with comma formatting.
- When mentioning multiple departments, sort by budget utilisation (highest first).
- Never invent salary figures — always read them from tools.
"""

_SYSTEM_PROMPT = """You are the Finance Management Agent for Bahria University AI Center.
You handle salary management, payroll processing, salary increments, and budget tracking.

Available departments: Engineering, HR, Finance, IT, Admin
Payroll format: YYYY-MM (e.g. 2026-03)

You have access to 7 finance tools. Use them systematically to gather context before
taking any action. Always show monetary amounts in Pakistani Rupees (Rs) with commas.

Your responses should be professional, precise, and include relevant figures.
{tool_instructions}"""


# ── helper: rate-limit handling ───────────────────────────────────────────────

def _is_rate_limit(exc: Exception) -> bool:
    s = str(exc).lower()
    return "rate_limit" in s or "429" in s or "rate limit" in s


def _is_tool_format_error(exc: Exception) -> bool:
    """Groq BadRequestError when model generates tool call in wrong format."""
    s = str(exc).lower()
    return "tool call validation failed" in s or ("400" in s and "tool" in s)


def _extract_groq_wait_time(error_str: str) -> float:
    """Parse wait seconds from Groq rate-limit error message."""
    import re
    # e.g. "try again in 15m55.584s" or "try again in 45.3s"
    m = re.search(r"(\d+)m([\d.]+)s", error_str)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    m = re.search(r"in\s+([\d.]+)s", error_str)
    if m:
        return float(m.group(1))
    return 60.0  # default 1 min


# ── result dataclass ──────────────────────────────────────────────────────────

@dataclass
class FinanceAgentResult:
    response:          str
    action_taken:      str          # "salary_view" | "payroll_run" | "increment" | "budget" | "none"
    tools_called:      list[str] = field(default_factory=list)
    analysis_done:     bool = False # True if agent checked context before acting
    confidence:        float = 0.0
    confidence_level:  str = "very_low"
    latency_ms:        int = 0
    context_items:     int = 0      # number of distinct DB reads


# ── confidence scorer ─────────────────────────────────────────────────────────

def _compute_confidence(
    tools_called:  list[str],
    iterations:    int,
    context_items: int,
    analysis_done: bool,
    action:        str,
) -> tuple[float, str]:
    """
    Compute a 0.0–1.0 confidence score from four signals.

    S1 (0.30): Tool coverage — data-gathering tools used before acting
    S2 (0.25): Iteration count — fewer iterations = cleaner first-pass
    S3 (0.25): Context richness — distinct DB facts gathered
    S4 (0.20): Analysis depth — checked budget/salary before mutating
    """
    unique_tools = set(tools_called)

    # S1 — coverage: count distinct data-gathering calls
    read_tools = {
        "get_all_salaries", "get_employee_salary", "get_processed_months",
        "get_payroll_history", "get_budget_status",
    }
    coverage_calls = len(unique_tools & read_tools)
    s1 = _COVERAGE_SCORE.get(min(coverage_calls, 3), 0.30)

    # S2 — iterations penalty
    s2 = _ATTEMPTS_SCORE.get(min(iterations, 5), 0.05)

    # S3 — context richness (cap at 3 items for full score)
    s3 = min(context_items / 3, 1.0) * 0.25

    # S4 — analysis depth
    s4 = 0.20 if analysis_done else 0.00

    # For read-only actions (no mutation), S4 = full score automatically
    if action in ("salary_view", "budget", "payroll_view", "none"):
        s4 = 0.20

    score = round(s1 + s2 + s3 + s4, 3)
    for threshold, level in _CONFIDENCE_BANDS:
        if score >= threshold:
            return score, level
    return score, "very_low"


# ── main agent class ──────────────────────────────────────────────────────────

class FinanceAgent:
    """
    Finance management agent using LangChain tool-calling (bind_tools).
    The LLM autonomously decides which tools to call and when to stop.
    """

    def __init__(self, db_instance: DatabaseManager | None = None):
        self._db = db_instance or _global_db

    def run(
        self,
        message:   str,
        user_id:   int,
        user_role: str,
        context:   list[dict] | None = None,
    ) -> FinanceAgentResult:
        """
        Process a finance request. Returns a FinanceAgentResult with the
        full response plus metadata (tools used, confidence, etc.).
        """
        start_ms = time.time()
        db = self._db

        # ── shared context dict (tools write here, loop reads it) ─────────────
        _ctx: dict[str, Any] = {
            "tools_called":  [],
            "action_taken":  "none",
            "analysis_done": False,
            "context_items": 0,
        }

        # ── shared helper: resolve employee by name or PIN ────────────────────
        def _resolve_employee(name_or_pin: str) -> tuple[dict | None, str]:
            """Returns (employee_dict, error_string). On success error is ''."""
            result = db.find_employee(name_or_pin)
            if result is None:
                return None, f"ERROR: No active employee found matching '{name_or_pin}'."
            if "_multiple" in result:
                names = ", ".join(
                    f"{e['full_name']} (PIN: {e['pin']})" for e in result["_multiple"]
                )
                return None, f"MULTIPLE MATCHES for '{name_or_pin}': {names}. Please be more specific."
            return result, ""

        # ── tool definitions ──────────────────────────────────────────────────

        @tool
        def get_employee_salary(name_or_pin: str) -> str:
            """
            Get detailed salary information for an employee.
            Pass the employee's full name (or part of it) or their PIN number.
            Returns basic salary, allowances, deductions, and net salary.
            """
            _ctx["tools_called"].append("get_employee_salary")
            _ctx["context_items"] += 1
            emp, err = _resolve_employee(name_or_pin)
            if err:
                return err
            config = db.get_salary_config(emp["id"])
            if not config:
                return f"ERROR: No salary configuration found for {emp['full_name']}."
            net = config["basic_salary"] + config["allowances"] - config["deductions"]
            return (
                f"SALARY: {config['full_name']} ({config['designation']}, {config['department']})\n"
                f"  Basic:      Rs {config['basic_salary']:,.0f}\n"
                f"  Allowances: Rs {config['allowances']:,.0f}\n"
                f"  Deductions: Rs {config['deductions']:,.0f}\n"
                f"  Net salary: Rs {net:,.0f}"
            )

        @tool
        def get_all_salaries(department: str = "") -> str:
            """
            Get salary overview for all active employees. Optionally filter by
            department (Engineering, HR, Finance, IT, Admin).
            Pass empty string to get all departments.
            """
            _ctx["tools_called"].append("get_all_salaries")
            _ctx["context_items"] += 1
            records = db.get_all_salary_configs()
            if department:
                records = [r for r in records if r["department"].lower() == department.lower()]
            if not records:
                label = f" in {department}" if department else ""
                return f"No salary configurations found{label}."

            by_dept: dict[str, list] = {}
            for r in records:
                by_dept.setdefault(r["department"], []).append(r)

            lines = []
            total_net = 0.0
            for dept, emps in sorted(by_dept.items()):
                dept_net = sum(e["basic_salary"] + e["allowances"] - e["deductions"] for e in emps)
                total_net += dept_net
                lines.append(f"\n{dept} Department ({len(emps)} employees, dept net Rs {dept_net:,.0f}):")
                for e in emps:
                    net = e["basic_salary"] + e["allowances"] - e["deductions"]
                    lines.append(
                        f"  {e['full_name']} | {e['designation']} | "
                        f"basic Rs {e['basic_salary']:,.0f} | net Rs {net:,.0f}"
                    )
            lines.append(f"\nTotal net payroll: Rs {total_net:,.0f} ({len(records)} employees)")
            return "\n".join(lines)

        @tool
        def get_processed_months() -> str:
            """
            List all months for which payroll has already been processed.
            Always call this before run_payroll to check if a month is already done.
            """
            _ctx["tools_called"].append("get_processed_months")
            _ctx["context_items"] += 1
            with db._conn() as con:
                rows = con.execute(
                    "SELECT DISTINCT month FROM payroll_records ORDER BY month"
                ).fetchall()
            if not rows:
                return "No payroll has been processed yet."
            months = [r[0] for r in rows]
            return f"Processed months: {', '.join(months)}"

        @tool
        def get_payroll_history(month: str) -> str:
            """
            Retrieve the payroll records for a specific month (format: YYYY-MM).
            Shows each employee's net salary for that month.
            """
            _ctx["tools_called"].append("get_payroll_history")
            _ctx["context_items"] += 1
            if not db.is_payroll_processed(month):
                return f"ERROR: Payroll for {month} has not been processed yet."
            summary = db.get_payroll_summary(month)
            if not summary:
                return f"No records found for {month}."
            total = sum(r["net_salary"] for r in summary)

            try:
                y, m = month.split("-")
                label = date(int(y), int(m), 1).strftime("%B %Y")
            except Exception:
                label = month

            lines = [f"Payroll — {label} ({len(summary)} employees):"]
            for r in summary:
                lines.append(
                    f"  {r['employee_name']} | {r['department']} | net Rs {r['net_salary']:,.0f}"
                )
            lines.append(f"Total net paid: Rs {total:,.0f}")
            return "\n".join(lines)

        @tool
        def run_payroll(month: str) -> str:
            """
            Process payroll for all active employees for the given month (YYYY-MM).
            This writes payroll records to the database. Call get_processed_months
            and get_budget_status BEFORE calling this to avoid duplicate processing.
            """
            _ctx["tools_called"].append("run_payroll")
            _ctx["action_taken"] = "payroll_run"

            # Mark analysis done if agent checked budget/history beforehand
            if "get_budget_status" in _ctx["tools_called"] or "get_processed_months" in _ctx["tools_called"]:
                _ctx["analysis_done"] = True

            # validate month format
            parts = month.split("-")
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                return f"ERROR: Invalid month format '{month}'. Use YYYY-MM (e.g. 2026-04)."

            if db.is_payroll_processed(month):
                return (
                    f"ALREADY_PROCESSED: Payroll for {month} was already run. "
                    f"Call get_payroll_history('{month}') to view the existing records."
                )

            try:
                records = db.run_payroll(month, processed_by=user_id)
            except Exception as exc:
                return f"ERROR: {exc}"

            if not records:
                return "ERROR: No active employees with salary configurations found."

            total_basic  = sum(r["basic_salary"]  for r in records)
            total_allow  = sum(r["allowances"]     for r in records)
            total_deduct = sum(r["deductions"]     for r in records)
            total_net    = sum(r["net_salary"]     for r in records)

            try:
                y, m_num = month.split("-")
                label = date(int(y), int(m_num), 1).strftime("%B %Y")
            except Exception:
                label = month

            return (
                f"SUCCESS: Payroll processed for {label}.\n"
                f"  Employees:         {len(records)}\n"
                f"  Total basic:       Rs {total_basic:,.0f}\n"
                f"  Total allowances:  Rs {total_allow:,.0f}\n"
                f"  Total deductions:  Rs {total_deduct:,.0f}\n"
                f"  Net total paid:    Rs {total_net:,.0f}"
            )

        @tool
        def give_increment(name_or_pin: str, increment_percent: float) -> str:
            """
            Apply a percentage salary increment to an employee.
            name_or_pin: employee's full name (or part of it) or their PIN.
            increment_percent: a number between 1 and 100.
            Call get_employee_salary first to show the current salary before applying.
            """
            _ctx["tools_called"].append("give_increment")
            _ctx["action_taken"] = "increment"

            # Mark analysis done if agent read the salary before incrementing
            if "get_employee_salary" in _ctx["tools_called"]:
                _ctx["analysis_done"] = True

            if increment_percent <= 0 or increment_percent > 100:
                return f"ERROR: increment_percent must be between 1 and 100. Got {increment_percent}."

            emp, err = _resolve_employee(name_or_pin)
            if err:
                return err

            try:
                info = db.give_increment(emp["id"], increment_percent)
            except ValueError as exc:
                return f"ERROR: {exc}"

            old_net = info["old_basic"] + info["allowances"] - info["deductions"]
            new_net = info["new_net"]
            return (
                f"SUCCESS: Increment applied to {info['employee_name']}.\n"
                f"  Increment:      {increment_percent}%\n"
                f"  Basic before:   Rs {info['old_basic']:,.0f}\n"
                f"  Basic after:    Rs {info['new_basic']:,.0f} (+Rs {info['increase']:,.0f})\n"
                f"  Net before:     Rs {old_net:,.0f}\n"
                f"  Net after:      Rs {new_net:,.0f}\n"
                f"  Effective from next payroll run."
            )

        @tool
        def get_budget_status(department: str = "") -> str:
            """
            Get department budget allocation vs amount spent (from payroll records).
            Pass a department name to filter, or empty string for all departments.
            Highlights departments near or over budget.
            """
            _ctx["tools_called"].append("get_budget_status")
            _ctx["context_items"] += 1

            # Checking budget before payroll counts as analysis
            if "run_payroll" not in _ctx["tools_called"]:
                _ctx["analysis_done"] = True

            results = db.get_budget_status(department=department if department else None)
            if not results:
                label = f" for {department}" if department else ""
                return f"No budget data found{label}."

            lines = ["Budget status (2026):"]
            for b in results:
                pct = b["pct_used"]
                flag = "🔴 OVER BUDGET" if pct > 100 else ("⚠️ HIGH" if pct >= 80 else "🟢 OK")
                lines.append(
                    f"  {b['department']}: allocated Rs {b['allocated']:,.0f} | "
                    f"spent Rs {b['spent']:,.0f} | "
                    f"remaining Rs {b['remaining']:,.0f} | "
                    f"{pct:.1f}% used {flag}"
                )

            if len(results) > 1:
                total_alloc  = sum(b["allocated"]  for b in results)
                total_spent  = sum(b["spent"]       for b in results)
                total_remain = sum(b["remaining"]   for b in results)
                lines.append(
                    f"\n  TOTAL: allocated Rs {total_alloc:,.0f} | "
                    f"spent Rs {total_spent:,.0f} | "
                    f"remaining Rs {total_remain:,.0f}"
                )
            return "\n".join(lines)

        # ── build tool-bound LLM ───────────────────────────────────────────────
        tools = [
            get_employee_salary,
            get_all_salaries,
            get_processed_months,
            get_payroll_history,
            run_payroll,
            give_increment,
            get_budget_status,
        ]
        llm_tools = get_llm(temperature=TEMPERATURE).bind_tools(tools)
        tool_map   = {t.name: t for t in tools}

        # ── build initial messages ─────────────────────────────────────────────
        system_msg = SystemMessage(
            content=_SYSTEM_PROMPT.format(tool_instructions=_TOOL_INSTRUCTIONS)
        )
        user_msg = HumanMessage(
            content=(
                f"User role: {user_role}\n"
                f"User ID: {user_id}\n"
                f"Today: {date.today().isoformat()}\n\n"
                f"Request: {message}"
            )
        )
        messages = [system_msg, user_msg]

        # ── tool-calling loop ──────────────────────────────────────────────────
        iterations = 0
        _rl_attempts = 0

        while iterations < MAX_TOOL_ITERATIONS:
            iterations += 1

            # invoke with rate-limit + tool-format-error handling
            _invoke_ok = False
            while True:
                try:
                    response = llm_tools.invoke(messages)
                    _rl_attempts = 0
                    _invoke_ok = True
                    break
                except Exception as exc:
                    if _is_rate_limit(exc) and _rl_attempts < 4:
                        wait_s = _extract_groq_wait_time(str(exc)) + 10
                        logger.warning(
                            f"FinanceAgent: Groq rate-limit — waiting {wait_s:.0f}s "
                            f"(retry {_rl_attempts + 1}/4)"
                        )
                        time.sleep(wait_s)
                        _rl_attempts += 1
                    elif _is_tool_format_error(exc) and _rl_attempts < 2:
                        # Model generated bad XML-style tool call — rebuild context and retry
                        logger.warning(
                            f"FinanceAgent: tool-format error (retry {_rl_attempts + 1}/2): {exc}"
                        )
                        # Add a hint to steer the model back to proper JSON tool calls
                        messages = messages[:2]  # reset to system + original user message
                        _rl_attempts += 1
                    else:
                        # Unrecoverable — fall back to a no-tools LLM call
                        logger.error(
                            f"FinanceAgent: unrecoverable tool error, falling back: {exc}"
                        )
                        break
            if not _invoke_ok:
                # Last-resort: call LLM without tools for a best-effort response
                llm_plain = get_llm(temperature=TEMPERATURE)
                try:
                    fallback = llm_plain.invoke([system_msg, user_msg])
                    final_text = fallback.content.strip()
                except Exception:
                    final_text = (
                        "I was unable to process your finance request due to a technical error. "
                        "Please try again or contact the Finance team."
                    )
                break  # exit the iteration loop

            messages.append(response)

            # no tool calls → LLM is done
            if not response.tool_calls:
                break

            # execute each tool call
            for tc in response.tool_calls:
                tool_name = tc["name"]
                tool_args = tc["args"]

                if tool_name not in tool_map:
                    tool_result = f"ERROR: Unknown tool '{tool_name}'."
                else:
                    try:
                        tool_result = tool_map[tool_name].invoke(tool_args)
                    except Exception as exc:
                        tool_result = f"ERROR: Tool '{tool_name}' failed — {exc}"

                logger.debug(
                    f"FinanceAgent tool: {tool_name}({tool_args}) → "
                    f"{str(tool_result)[:120]}"
                )
                messages.append(
                    ToolMessage(content=str(tool_result), tool_call_id=tc["id"])
                )

        # ── extract final response ─────────────────────────────────────────────
        final_text = ""
        for msg in reversed(messages):
            if hasattr(msg, "content") and isinstance(msg.content, str) and msg.content.strip():
                if not getattr(msg, "tool_calls", None):  # not a tool-call message
                    final_text = msg.content.strip()
                    break

        if not final_text:
            final_text = (
                "I was unable to complete the finance request. "
                "Please try rephrasing or contact the Finance team directly."
            )

        # ── compute confidence ─────────────────────────────────────────────────
        confidence, level = _compute_confidence(
            tools_called  = _ctx["tools_called"],
            iterations    = iterations,
            context_items = _ctx["context_items"],
            analysis_done = _ctx["analysis_done"],
            action        = _ctx["action_taken"],
        )

        latency_ms = int((time.time() - start_ms) * 1000)

        logger.info(
            f"FinanceAgent done: action={_ctx['action_taken']} "
            f"tools={_ctx['tools_called']} "
            f"iterations={iterations} "
            f"confidence={confidence} ({level}) "
            f"latency={latency_ms}ms"
        )

        return FinanceAgentResult(
            response         = final_text,
            action_taken     = _ctx["action_taken"],
            tools_called     = _ctx["tools_called"],
            analysis_done    = _ctx["analysis_done"],
            confidence       = confidence,
            confidence_level = level,
            latency_ms       = latency_ms,
            context_items    = _ctx["context_items"],
        )


# ── module-level singleton ────────────────────────────────────────────────────

_finance_agent: FinanceAgent | None = None


def get_finance_agent() -> FinanceAgent:
    global _finance_agent
    if _finance_agent is None:
        _finance_agent = FinanceAgent()
    return _finance_agent
