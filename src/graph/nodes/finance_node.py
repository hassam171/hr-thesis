"""
Finance Node — autonomous Finance department agent.

Handles:
  FINANCE_VIEW_SALARIES — show all employee salaries
  FINANCE_RUN_PAYROLL   — process monthly payroll for all employees
  FINANCE_INCREMENT     — give a salary increment to an employee
  FINANCE_BUDGET_QUERY  — show department budget allocation vs spent

Access: Finance role + DBA only (enforced by auth_node).

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
"""
from __future__ import annotations

from src.db.database import db
from src.graph.permissions import Intent
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── helpers ───────────────────────────────────────────────────────────────────

def _fmt(amount: float) -> str:
    """Format a number as Pakistani Rupee with commas."""
    return f"Rs {amount:,.0f}"


# ── task handlers ─────────────────────────────────────────────────────────────

def _view_salaries(state: AgentState) -> AgentState:
    records = db.get_all_salary_configs()
    if not records:
        return {**state, "response": "No salary configurations found. Please run the seed script first."}

    # group by department
    by_dept: dict[str, list] = {}
    for r in records:
        by_dept.setdefault(r["department"], []).append(r)

    lines = ["### Employee Salary Overview\n"]
    total_net = 0.0

    for dept, emps in sorted(by_dept.items()):
        lines.append(f"**{dept} Department**")
        lines.append("| Name | Designation | Basic | Allowances | Deductions | Net |")
        lines.append("|---|---|---|---|---|---|")
        for e in emps:
            lines.append(
                f"| {e['full_name']} | {e['designation']} "
                f"| {_fmt(e['basic_salary'])} "
                f"| {_fmt(e['allowances'])} "
                f"| {_fmt(e['deductions'])} "
                f"| **{_fmt(e['net_salary'])}** |"
            )
            total_net += e["net_salary"]
        lines.append("")

    lines.append(f"---")
    lines.append(f"**Total monthly payroll cost: {_fmt(total_net)}**  ({len(records)} employees)")

    return {**state, "response": "\n".join(lines)}


def _run_payroll(state: AgentState) -> AgentState:
    slots  = state.get("slots", {})
    month  = slots.get("month", "").strip()
    user_id = state.get("user_id")

    if not month:
        return {**state, "response": "Please specify the month to process payroll for (e.g. **2026-03**)."}

    # validate format loosely
    parts = month.split("-")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return {**state, "response": f"Month format should be YYYY-MM (e.g. 2026-03). Got: `{month}`"}

    if db.is_payroll_processed(month):
        summary = db.get_payroll_summary(month)
        total   = sum(r["net_salary"] for r in summary)
        return {
            **state,
            "response": (
                f"Payroll for **{month}** was already processed. "
                f"{len(summary)} employees | Total net: {_fmt(total)}\n\n"
                f"Use a different month or contact DBA if you need to reprocess."
            ),
        }

    records = db.run_payroll(month, processed_by=user_id)
    if not records:
        return {**state, "response": "No active employees with salary configurations found."}

    total_basic      = sum(r["basic_salary"] for r in records)
    total_allowances = sum(r["allowances"]   for r in records)
    total_deductions = sum(r["deductions"]   for r in records)
    total_net        = sum(r["net_salary"]   for r in records)

    lines = [f"### Payroll Processed — {month}\n"]
    lines.append("| Employee | Department | Net Salary |")
    lines.append("|---|---|---|")
    for r in records:
        lines.append(f"| {r['employee_name']} | {r['department']} | {_fmt(r['net_salary'])} |")

    lines.append("")
    lines.append("**Summary**")
    lines.append(f"- Total Basic:       {_fmt(total_basic)}")
    lines.append(f"- Total Allowances:  {_fmt(total_allowances)}")
    lines.append(f"- Total Deductions:  {_fmt(total_deductions)}")
    lines.append(f"- **Net Payroll:     {_fmt(total_net)}**")
    lines.append(f"\n✅ {len(records)} employees paid. All employees have been notified.")

    return {**state, "response": "\n".join(lines)}


def _give_increment(state: AgentState) -> AgentState:
    slots       = state.get("slots", {})
    name_or_pin = slots.get("employee_name_or_pin", "").strip()
    pct_raw     = slots.get("increment_percent", "")

    if not name_or_pin:
        return {**state, "response": "Please provide the employee name or PIN."}

    # parse percentage
    try:
        pct = float(str(pct_raw).replace("%", "").strip())
        if pct <= 0 or pct > 100:
            raise ValueError
    except ValueError:
        return {**state, "response": f"Invalid increment percentage: `{pct_raw}`. Please provide a number between 1 and 100."}

    result = db.find_employee(name_or_pin)

    if result is None:
        return {**state, "response": f"No active employee found matching **'{name_or_pin}'**."}

    if "_multiple" in result:
        names = ", ".join(e["full_name"] for e in result["_multiple"])
        return {**state, "response": f"Multiple employees match **'{name_or_pin}'**: {names}. Please be more specific."}

    try:
        info = db.give_increment(result["id"], pct)
    except ValueError as e:
        return {**state, "response": str(e)}

    response = (
        f"### Salary Increment Applied ✅\n\n"
        f"**Employee:** {info['employee_name']} — {info['designation']}\n\n"
        f"| | Before | After |\n"
        f"|---|---|---|\n"
        f"| Basic Salary | {_fmt(info['old_basic'])} | **{_fmt(info['new_basic'])}** |\n"
        f"| Allowances | {_fmt(info['allowances'])} | {_fmt(info['allowances'])} |\n"
        f"| Deductions | {_fmt(info['deductions'])} | {_fmt(info['deductions'])} |\n"
        f"| **Net Salary** | {_fmt(info['old_basic'] + info['allowances'] - info['deductions'])} "
        f"| **{_fmt(info['new_net'])}** |\n\n"
        f"Increment: **{pct}%** (+{_fmt(info['increase'])} to basic). "
        f"Effective from next payroll run."
    )
    return {**state, "response": response}


def _budget_query(state: AgentState) -> AgentState:
    slots      = state.get("slots", {})
    department = slots.get("department", "").strip() or None

    results = db.get_budget_status(department=department)
    if not results:
        dept_msg = f" for **{department}**" if department else ""
        return {**state, "response": f"No budget data found{dept_msg} for 2026."}

    lines = ["### Department Budget Status — 2026\n"]
    lines.append("| Department | Allocated | Spent (Payroll) | Remaining | % Used |")
    lines.append("|---|---|---|---|---|")

    for b in results:
        pct_bar = "🟢" if b["pct_used"] < 60 else ("🟡" if b["pct_used"] < 85 else "🔴")
        lines.append(
            f"| {b['department']} "
            f"| {_fmt(b['allocated'])} "
            f"| {_fmt(b['spent'])} "
            f"| **{_fmt(b['remaining'])}** "
            f"| {pct_bar} {b['pct_used']}% |"
        )

    if len(results) > 1:
        total_alloc   = sum(b["allocated"] for b in results)
        total_spent   = sum(b["spent"]     for b in results)
        total_remain  = sum(b["remaining"] for b in results)
        lines.append(f"| **TOTAL** | **{_fmt(total_alloc)}** | **{_fmt(total_spent)}** | **{_fmt(total_remain)}** | — |")

    lines.append("\n_Spent = sum of net salaries from processed payroll in 2026._")
    return {**state, "response": "\n".join(lines)}


# ── main entry point ──────────────────────────────────────────────────────────

def run(state: AgentState) -> AgentState:
    intent = state.get("intent", "")
    logger.debug(f"finance_node: intent={intent}")

    if intent == Intent.FINANCE_VIEW_SALARIES:
        return _view_salaries(state)
    elif intent == Intent.FINANCE_RUN_PAYROLL:
        return _run_payroll(state)
    elif intent == Intent.FINANCE_INCREMENT:
        return _give_increment(state)
    elif intent == Intent.FINANCE_BUDGET_QUERY:
        return _budget_query(state)
    else:
        return {**state, "response": "Finance operation not recognized. Try: 'show salaries', 'run payroll for March 2026', 'give [name] a 10% increment', or 'show budget for [department]'."}
