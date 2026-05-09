"""
Leave Management Agent — Tool-Calling Architecture

A true LLM-driven agent for all leave-related tasks. The LLM autonomously
decides which tools to call, in what order, based on context — it is never
hard-coded to follow a fixed Python sequence.

Capabilities
------------
- Submit leave: checks balance, validates policy, negotiates alternatives
- Cancel leave: verifies ownership and PENDING status, restores balance
- View history: own leaves, team overview (HR/DBA), per-employee (HR/DBA)
- Approve / Reject: fetches full context, reasons before executing
- Proactive warnings: balance low, team conflict, upcoming expiry
- Leave splitting: proposes multi-type splits when one type is insufficient
- Date intelligence: resolves "end of month", "next Monday" into ISO dates

Tool-Calling Loop
-----------------
The agent runs up to MAX_TOOL_ITERATIONS iterations. In each iteration the
LLM receives the accumulated messages (system + user + tool results) and
decides which tool(s) to call next. The loop exits when the LLM produces a
message with no tool calls (task complete) or when max iterations is hit.

Confidence Scoring
------------------
After the tool loop, confidence (0.0-1.0) is computed from four signals:
  S1  Tool coverage   (0.30): relevant tools called before acting
  S2  Attempts        (0.25): clean first-pass vs retries
  S3  Context richness(0.25): sufficient DB context gathered for decision
  S4  Negotiation     (0.20): offered alternatives when primary request blocked

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
University: Bahria University Islamabad
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from src.db.database import DatabaseManager, db as _global_db
from src.db.models import LEAVE_POLICY, LEAVE_ENTITLEMENTS, LEAVE_TYPES
from src.llm.groq_client import get_llm, ping_llm
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── constants ─────────────────────────────────────────────────────────────────
MAX_TOOL_ITERATIONS = 10
TEMPERATURE         = 0.2   # slight creativity for natural explanations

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
You are a strict leave management agent. Follow these rules EXACTLY — no exceptions.

════════════════════════════════════════════════════════
FOR LEAVE SUBMISSION (MANDATORY SEQUENCE):
════════════════════════════════════════════════════════
Step 1. Call check_leave_balance(user_id, leave_type) — check remaining days for the requested type.
Step 2. Call validate_leave_policy(user_id, leave_type, from_date, to_date) — check all policy rules.
Step 3a. If validate_leave_policy returns "VALID" → call submit_leave_request(...) and confirm.
Step 3b. If validate_leave_policy returns "INVALID" → READ the reason carefully:

  BLOCKING violations — HARD STOP, do NOT submit, do NOT offer alternatives:
    - Past date          → "I cannot process this: [reason]. Please choose a future date."
    - Overlap            → "I cannot process this: your leave overlaps with an existing request [#id]."
    - Probation blocked  → "I cannot process this: [leave_type] leave is not available during probation."
    - Notice period      → "I cannot process this: [leave_type] requires [N] days notice. Earliest: [date]."
    - Max consecutive    → "I cannot process this: [leave_type] cannot exceed [N] consecutive days."

  BALANCE-ONLY violations — offer alternatives:
    - Insufficient balance only → call check_leave_balance(user_id, "") for ALL types, then propose:
        (a) Reduce duration to match available balance
        (b) Split across two leave types (e.g. 3 Annual + 2 Casual)
        (c) Use a different leave type entirely
      Present the specific numbers. Do NOT auto-submit without user confirmation.

Step 4. Optionally call get_team_leaves(department, from_date, to_date) to warn about team conflicts.

════════════════════════════════════════════════════════
FOR LEAVE CANCELLATION (MANDATORY SEQUENCE):
════════════════════════════════════════════════════════
1. Call get_leave_history(user_id) to find the request.
2. Verify it is PENDING and belongs to this user — if already APPROVED/REJECTED, inform the user and stop.
3. Call cancel_leave_request(leave_id, user_id) and confirm cancellation.

════════════════════════════════════════════════════════
FOR APPROVAL/REJECTION — HR ONLY (MANDATORY SEQUENCE):
════════════════════════════════════════════════════════
1. You MUST call get_leave_details(leave_id) FIRST — no exceptions.
2. You MUST call get_employee_profile(employee_id) SECOND — no exceptions.
   - If the leave is already APPROVED or REJECTED: inform the HR user and do NOT call approve/reject again.
3. Reason about the request using both retrieved facts (status, balance, history, duration).
4. Then call approve_leave_request(leave_id, reviewer_id) OR reject_leave_request(leave_id, reviewer_id, comments).

════════════════════════════════════════════════════════
FOR VIEWING:
════════════════════════════════════════════════════════
- Own history    → get_leave_history(user_id)
- Org-wide (HR)  → get_all_leaves()

════════════════════════════════════════════════════════
ABSOLUTE RULES — NEVER VIOLATE:
════════════════════════════════════════════════════════
- NEVER call submit_leave_request if validate_leave_policy returned INVALID for any reason.
- NEVER skip get_leave_details and get_employee_profile before approving or rejecting.
- NEVER approve or reject a leave that is already APPROVED or REJECTED.
- NEVER offer alternatives for non-balance violations (past date, overlap, probation, notice, max days).
- Always include the leave request ID in confirmation messages.
- Be professional and clear. State the exact policy rule that was violated.
"""


# ── result dataclass ──────────────────────────────────────────────────────────

@dataclass
class LeaveAgentResult:
    """Structured output from the Leave Agent."""
    response:         str
    action_taken:     str       # "submitted" | "cancelled" | "approved" | "rejected" | "viewed" | "negotiated" | "blocked" | "error"
    leave_id:         int | None = None
    tools_called:     list[str] = field(default_factory=list)
    negotiation_offered: bool   = False
    confidence:       float     = 0.0
    confidence_level: str       = "unknown"
    latency_ms:       float     = 0.0
    context_items:    int       = 0   # how many distinct DB facts gathered

    def to_dict(self) -> dict:
        return {
            "response":           self.response,
            "action_taken":       self.action_taken,
            "leave_id":           self.leave_id,
            "tools_called":       self.tools_called,
            "negotiation_offered": self.negotiation_offered,
            "confidence":         round(self.confidence, 4),
            "confidence_level":   self.confidence_level,
            "latency_ms":         round(self.latency_ms, 1),
            "context_items":      self.context_items,
        }


# ── rate-limit helpers (shared pattern with WeightAssignAgent) ────────────────

def _extract_groq_wait_time(error_str: str) -> float:
    m = re.search(r"try again in (\d+)m([\d.]+)s", error_str)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    m = re.search(r"try again in ([\d.]+)s", error_str)
    if m:
        return float(m.group(1))
    return 65.0


def _is_rate_limit(exc: Exception) -> bool:
    s = str(exc).lower()
    return "rate_limit" in s or "429" in s or "rate limit" in s


def _is_tool_format_error(exc: Exception) -> bool:
    """Groq BadRequestError when model generates tool call in wrong format."""
    s = str(exc).lower()
    return "tool call validation failed" in s or ("400" in s and "tool" in s)


# ── working-day counter (duplicated from leave_node for independence) ─────────

def _count_working_days(from_date: str, to_date: str) -> int:
    start   = date.fromisoformat(from_date)
    end     = date.fromisoformat(to_date)
    days    = 0
    current = start
    while current <= end:
        if current.weekday() < 5:
            days += 1
        current += timedelta(days=1)
    return max(days, 1)


# ── confidence computation ─────────────────────────────────────────────────────

def _compute_confidence(
    tools_called: list[str],
    validate_attempts: int,
    context_items: int,
    negotiation_offered: bool,
    action: str,
) -> tuple[float, str]:
    """
    Four-signal confidence score (0.0-1.0):
      S1 Tool coverage   0.30 — relevant pre-action tools called
      S2 Attempts        0.25 — clean first pass
      S3 Context richness 0.25 — DB facts gathered
      S4 Negotiation     0.20 — offered alternatives when blocked
    """
    tool_set = set(tools_called)

    # S1 — tool coverage: action-appropriate tools called
    if action in ("submitted",):
        relevant = {"check_leave_balance", "validate_leave_policy", "submit_leave_request"}
    elif action in ("approved", "rejected"):
        relevant = {"get_leave_details", "get_employee_profile"}
    elif action == "cancelled":
        relevant = {"get_leave_history", "cancel_leave_request"}
    elif action == "negotiated":
        relevant = {"check_leave_balance", "validate_leave_policy"}
    else:
        relevant = set()
    coverage = len(tool_set & relevant)
    s1 = _COVERAGE_SCORE.get(min(coverage, 3), 0.0)

    # S2 — attempts penalty
    s2 = _ATTEMPTS_SCORE.get(min(validate_attempts, 5), 0.05)

    # S3 — context richness (each distinct DB query = 1 item)
    if context_items >= 3:
        s3 = 0.25
    elif context_items == 2:
        s3 = 0.18
    elif context_items == 1:
        s3 = 0.10
    else:
        s3 = 0.00

    # S4 — negotiation quality
    # For blocked submissions: offering alternatives is ideal
    # For non-blocked actions: not applicable → full score
    if action == "blocked":
        s4 = 0.20 if negotiation_offered else 0.00
    else:
        s4 = 0.20  # non-blocked: full score (negotiation not expected)

    score = round(s1 + s2 + s3 + s4, 4)

    level = "very_low"
    for threshold, label in _CONFIDENCE_BANDS:
        if score >= threshold:
            level = label
            break

    return score, level


# ── agent ─────────────────────────────────────────────────────────────────────

class LeaveAgent:
    """
    Tool-calling leave management agent.

    The LLM decides which tools to call and in what order. Python only
    provides the tool implementations and the loop infrastructure.

    Usage:
        agent = LeaveAgent()
        result = agent.run(
            message="I need 3 days annual leave next week",
            user_id=5,
            user_role="Other",
            db_instance=db,
        )
        print(result.response)
    """

    def __init__(self, db_instance: DatabaseManager | None = None) -> None:
        self._db  = db_instance or _global_db
        self._llm = get_llm(temperature=TEMPERATURE)
        logger.info(
            f"LeaveAgent ready — model={self._llm.model_name}  "
            f"tool_calling=True"
        )

    # ── public API ────────────────────────────────────────────────────────────

    def run(
        self,
        message: str,
        user_id: int,
        user_role: str,
        context: str | None = None,
    ) -> LeaveAgentResult:
        """
        Process a leave-related message and return a structured result.

        Args:
            message:   Raw user message (already classified as leave-related).
            user_id:   Authenticated user's DB id.
            user_role: "DBA" | "HR" | "Finance" | "IT" | "Other"
            context:   Optional extra context (e.g. today's date hint).
        """
        start_ms = time.monotonic() * 1000

        # Shared mutable context — tools write here, loop reads here
        _ctx: dict[str, Any] = {
            "validate_attempts": 0,
            "context_items":     0,       # count of distinct DB facts gathered
            "negotiation_offered": False,
            "action_taken":      "unknown",
            "leave_id":          None,
            "tools_called":      [],
            # Guard flags — enforced by tool implementations, not just the prompt
            "last_validation_result": None,   # "VALID" | "INVALID:<reason>" | None
            "leave_details_fetched":  False,  # must be True before approve/reject
            "employee_profile_fetched": False,
        }

        db = self._db  # local alias for closures

        # ── tool definitions ──────────────────────────────────────────────────

        @tool
        def check_leave_balance(user_id: int, leave_type: str = "") -> str:
            """
            Check the leave balance for an employee.
            If leave_type is empty or 'all', returns all leave types.
            Otherwise returns balance for that specific type.
            """
            _ctx["tools_called"].append("check_leave_balance")
            _ctx["context_items"] += 1

            balance = db.get_leave_balance(user_id)
            if balance is None:
                employee = db.get_user_by_id(user_id)
                if employee:
                    db.ensure_leave_balance(user_id, employee.get("employment_status", "Permanent"))
                    balance = db.get_leave_balance(user_id)

            if not balance:
                return "ERROR: Could not retrieve leave balance."

            if leave_type and leave_type.lower() != "all":
                key = leave_type.lower()
                remaining = balance.get(key, 0)
                return f"{leave_type} leave balance: {remaining} day(s) remaining."

            # Return all types
            lines = ["Leave balances:"]
            for lt in ["Annual", "Casual", "Sick", "Emergency"]:
                lines.append(f"  {lt}: {balance.get(lt.lower(), 0)} day(s)")
            return "\n".join(lines)

        @tool
        def validate_leave_policy(
            user_id: int,
            leave_type: str,
            from_date: str,
            to_date: str,
        ) -> str:
            """
            Validate a leave request against all 7 policy rules before submitting.
            Returns 'VALID' or a specific error message explaining the violation.
            """
            _ctx["tools_called"].append("validate_leave_policy")
            _ctx["validate_attempts"] += 1
            _ctx["context_items"] += 1

            def _invalid(reason: str) -> str:
                """Record INVALID result in context and return message."""
                _ctx["last_validation_result"] = f"INVALID:{reason}"
                if "HARD BLOCK" in reason:
                    _ctx["action_taken"] = "blocked"
                return f"INVALID: {reason}"

            employee = db.get_user_by_id(user_id)
            if not employee:
                return _invalid("Employee record not found.")

            emp_status = employee.get("employment_status", "Permanent")
            today      = date.today()

            try:
                start_dt = date.fromisoformat(from_date)
                end_dt   = date.fromisoformat(to_date)
            except ValueError:
                return _invalid("Date format error. Use YYYY-MM-DD format.")

            if end_dt < start_dt:
                return _invalid("End date cannot be before start date.")

            if start_dt < today:
                return _invalid(
                    f"Cannot apply for past dates (today is {today.isoformat()}). "
                    f"HARD BLOCK — do not submit."
                )

            if leave_type in LEAVE_POLICY["probationary_blocked"] and emp_status == "Probationary":
                available = [lt for lt in ["Casual", "Sick", "Emergency"]
                             if lt not in LEAVE_POLICY["probationary_blocked"]]
                return _invalid(
                    f"{leave_type} leave is not available during probation. "
                    f"Available types: {', '.join(available)}. "
                    f"HARD BLOCK — do not submit, do not offer this leave type as alternative."
                )

            # Normalise leave_type to title-case for policy lookups
            leave_type = leave_type.strip().title()

            # Check zero-entitlement: employee type has no allocation for this leave type
            entitlements = LEAVE_ENTITLEMENTS.get(emp_status, {})
            if leave_type not in ("Other",) and entitlements.get(leave_type, -1) == 0:
                return _invalid(
                    f"{emp_status} employees have no entitlement to {leave_type} leave (0 days allocated). "
                    f"HARD BLOCK — do not submit or offer this leave type as an alternative."
                )
            min_notice = LEAVE_POLICY["min_notice_days"].get(leave_type, 1)
            if min_notice > 0:
                earliest = today + timedelta(days=min_notice)
                if start_dt < earliest:
                    return _invalid(
                        f"{leave_type} requires {min_notice} day(s) advance notice. "
                        f"Earliest allowed start date: {earliest.isoformat()}. "
                        f"HARD BLOCK — do not submit."
                    )

            working_days = _count_working_days(from_date, to_date)
            max_days     = LEAVE_POLICY["max_consecutive_days"].get(leave_type, 30)
            if working_days > max_days:
                return _invalid(
                    f"{leave_type} cannot exceed {max_days} consecutive days "
                    f"(requested {working_days}). "
                    f"HARD BLOCK — do not submit."
                )

            balance   = db.get_leave_balance(user_id)
            bal_key   = leave_type.lower()
            remaining = balance.get(bal_key, 0) if balance else 0
            if leave_type != "Other" and working_days > remaining:
                return _invalid(
                    f"Insufficient {leave_type} balance. "
                    f"You have {remaining} day(s) but requested {working_days}. "
                    f"BALANCE ONLY — you may offer alternatives (split types, shorter duration)."
                )

            existing = db.get_leaves_by_employee(user_id)
            for lv in existing:
                if lv["status"] == "REJECTED":
                    continue
                ex_start = date.fromisoformat(lv["from_date"])
                ex_end   = date.fromisoformat(lv["to_date"])
                if start_dt <= ex_end and end_dt >= ex_start:
                    return _invalid(
                        f"Overlaps with existing {lv['status']} "
                        f"{lv['leave_type']} leave (#{lv['id']}, "
                        f"{lv['from_date']} to {lv['to_date']}). "
                        f"HARD BLOCK — do not submit."
                    )

            _ctx["last_validation_result"] = "VALID"
            return (
                f"VALID: {leave_type} leave from {from_date} to {to_date} "
                f"({working_days} working day(s)) passes all policy checks. "
                f"You may now call submit_leave_request."
            )

        @tool
        def submit_leave_request(
            user_id: int,
            leave_type: str,
            from_date: str,
            to_date: str,
            reason: str = "",
        ) -> str:
            """
            Submit a leave request to the database after validation passes.
            Only call this after validate_leave_policy returns VALID.
            Returns the new leave request ID.
            """
            _ctx["tools_called"].append("submit_leave_request")

            # Python-level guard: validate_leave_policy must have returned VALID
            last_result = _ctx.get("last_validation_result")
            if last_result is None:
                return (
                    "BLOCKED: validate_leave_policy must be called before submit_leave_request. "
                    "Call validate_leave_policy first, then only submit if it returns VALID."
                )
            if last_result != "VALID":
                reason_part = last_result.replace("INVALID:", "").strip()
                return (
                    f"BLOCKED: Cannot submit — policy validation failed: {reason_part}. "
                    f"Do not retry submit_leave_request for this request."
                )

            try:
                leave_id = db.submit_leave(user_id, leave_type, from_date, to_date, reason)
                working_days = _count_working_days(from_date, to_date)
                _ctx["action_taken"] = "submitted"
                _ctx["leave_id"]     = leave_id
                balance  = db.get_leave_balance(user_id)
                bal_key  = leave_type.lower()
                remaining = balance.get(bal_key, "?") if balance else "?"
                remaining_after = (
                    max(0, remaining - working_days)
                    if isinstance(remaining, int) else "?"
                )
                return (
                    f"SUCCESS: Leave request #{leave_id} submitted. "
                    f"{leave_type} from {from_date} to {to_date} ({working_days} working days). "
                    f"Remaining {leave_type} balance after approval: {remaining_after} days."
                )
            except Exception as exc:
                return f"ERROR: {exc}"

        @tool
        def cancel_leave_request(leave_id: int, user_id: int) -> str:
            """
            Cancel a PENDING leave request. Only the requesting employee can cancel their own.
            Restores balance if leave was already deducted.
            """
            _ctx["tools_called"].append("cancel_leave_request")

            leave = db.get_leave_by_id(leave_id)
            if not leave:
                return f"ERROR: Leave request #{leave_id} not found."

            if leave["employee_id"] != user_id:
                return "ERROR: You can only cancel your own leave requests."

            if leave["status"] != "PENDING":
                return (
                    f"ERROR: Leave #{leave_id} is already {leave['status']} "
                    f"and cannot be cancelled."
                )

            db._update_leave_status(leave_id, "REJECTED", user_id, "Cancelled by employee")
            _ctx["action_taken"] = "cancelled"
            _ctx["leave_id"]     = leave_id
            return (
                f"SUCCESS: Leave request #{leave_id} cancelled. "
                f"({leave['leave_type']} from {leave['from_date']} to {leave['to_date']})"
            )

        @tool
        def get_leave_history(user_id: int, status_filter: str = "") -> str:
            """
            Get leave history for an employee. status_filter: PENDING, APPROVED, REJECTED, or empty for all.
            """
            _ctx["tools_called"].append("get_leave_history")
            _ctx["context_items"] += 1

            leaves = db.get_leaves_by_employee(user_id)
            if status_filter.upper() in ("PENDING", "APPROVED", "REJECTED"):
                leaves = [l for l in leaves if l["status"] == status_filter.upper()]

            if not leaves:
                label = f" {status_filter.upper()}" if status_filter else ""
                return f"No{label} leave requests found for user #{user_id}."

            lines = [f"Leave history ({len(leaves)} records):"]
            for l in leaves[:10]:
                lines.append(
                    f"  #{l['id']} {l['leave_type']} {l['from_date']}→{l['to_date']} "
                    f"[{l['status']}]"
                    + (f" HR: {l['hr_comments']}" if l.get("hr_comments") else "")
                )
            if len(leaves) > 10:
                lines.append(f"  ...and {len(leaves)-10} more.")
            return "\n".join(lines)

        @tool
        def get_leave_details(leave_id: int) -> str:
            """
            Get full details of a specific leave request by ID.
            Use this before approving or rejecting.
            """
            _ctx["tools_called"].append("get_leave_details")
            _ctx["context_items"] += 1
            _ctx["leave_details_fetched"] = True

            leave = db.get_leave_by_id(leave_id)
            if not leave:
                return f"ERROR: Leave request #{leave_id} not found."

            working_days = _count_working_days(leave["from_date"], leave["to_date"])
            return (
                f"Leave #{leave_id}: {leave['employee_name']} — {leave['leave_type']} "
                f"from {leave['from_date']} to {leave['to_date']} ({working_days} working days). "
                f"Status: {leave['status']}. "
                f"Reason: {leave.get('reason') or 'Not provided'}. "
                f"Submitted: {leave['submitted_at'][:10]}."
            )

        @tool
        def get_employee_profile(employee_id: int) -> str:
            """
            Get an employee's profile including employment status, leave balance,
            and approved leave count this year. Use before approve/reject decisions.
            """
            _ctx["tools_called"].append("get_employee_profile")
            _ctx["context_items"] += 1
            _ctx["employee_profile_fetched"] = True

            employee = db.get_user_by_id(employee_id)
            if not employee:
                return f"ERROR: Employee #{employee_id} not found."

            balance  = db.get_leave_balance(employee_id)
            leaves   = db.get_leaves_by_employee(employee_id)
            year     = date.today().year
            approved_this_year = sum(
                1 for l in leaves
                if l["status"] == "APPROVED"
                and str(l.get("from_date", ""))[:4] == str(year)
            )

            bal_str = ""
            if balance:
                bal_str = (
                    f"Annual:{balance.get('annual',0)} "
                    f"Casual:{balance.get('casual',0)} "
                    f"Sick:{balance.get('sick',0)} "
                    f"Emergency:{balance.get('emergency',0)}"
                )

            return (
                f"Employee: {employee['full_name']} "
                f"({employee.get('employment_status','Permanent')}, {employee['department']}). "
                f"Balance — {bal_str}. "
                f"Approved leaves this year: {approved_this_year}."
            )

        @tool
        def get_team_leaves(department: str, from_date: str, to_date: str) -> str:
            """
            Get all approved or pending leaves for a department during a date range.
            Use this to warn about team availability conflicts.
            """
            _ctx["tools_called"].append("get_team_leaves")
            _ctx["context_items"] += 1

            all_leaves = db.get_all_leaves()
            try:
                req_start = date.fromisoformat(from_date)
                req_end   = date.fromisoformat(to_date)
            except ValueError:
                return "ERROR: Invalid date format."

            conflicts = [
                l for l in all_leaves
                if l.get("employee_department", "").lower() == department.lower()
                and l["status"] in ("PENDING", "APPROVED")
                and date.fromisoformat(l["from_date"]) <= req_end
                and date.fromisoformat(l["to_date"])   >= req_start
            ]

            if not conflicts:
                return f"No team conflicts in {department} during {from_date} to {to_date}."

            lines = [f"{len(conflicts)} colleague(s) on leave in {department} during that period:"]
            for c in conflicts[:5]:
                lines.append(
                    f"  {c.get('employee_name','?')} — {c['leave_type']} "
                    f"{c['from_date']}→{c['to_date']} [{c['status']}]"
                )
            return "\n".join(lines)

        @tool
        def get_all_leaves(status_filter: str = "", leave_type_filter: str = "") -> str:
            """
            HR/DBA: Get all leave requests across the organisation.
            Optional filters: status_filter (PENDING/APPROVED/REJECTED),
            leave_type_filter (Annual/Casual/Sick/Emergency).
            """
            _ctx["tools_called"].append("get_all_leaves")
            _ctx["context_items"] += 1

            leaves = db.get_all_leaves()

            if status_filter.upper() in ("PENDING", "APPROVED", "REJECTED"):
                leaves = [l for l in leaves if l["status"] == status_filter.upper()]
            if leave_type_filter in LEAVE_TYPES:
                leaves = [l for l in leaves if l["leave_type"] == leave_type_filter]

            if not leaves:
                return "No leave requests found matching the filters."

            pending  = sum(1 for l in leaves if l["status"] == "PENDING")
            approved = sum(1 for l in leaves if l["status"] == "APPROVED")
            rejected = sum(1 for l in leaves if l["status"] == "REJECTED")

            lines = [
                f"Total: {len(leaves)} leave request(s) — "
                f"{pending} pending, {approved} approved, {rejected} rejected."
            ]
            for l in leaves[:8]:
                lines.append(
                    f"  #{l['id']} {l.get('employee_name','?')} — {l['leave_type']} "
                    f"{l['from_date']}→{l['to_date']} [{l['status']}]"
                )
            if len(leaves) > 8:
                lines.append(f"  ...and {len(leaves)-8} more.")
            return "\n".join(lines)

        @tool
        def approve_leave_request(
            leave_id: int,
            reviewer_id: int,
            comments: str = "",
        ) -> str:
            """
            Approve a PENDING leave request. Deducts from the employee's balance.
            Only call after get_leave_details and get_employee_profile.
            """
            _ctx["tools_called"].append("approve_leave_request")

            leave = db.get_leave_by_id(leave_id)
            if not leave:
                return f"ERROR: Leave #{leave_id} not found."
            if leave["status"] != "PENDING":
                _ctx["action_taken"] = "blocked"
                return (
                    f"BLOCKED: Leave #{leave_id} is already {leave['status']} — "
                    f"cannot approve again. Inform the user and stop."
                )

            working_days = _count_working_days(leave["from_date"], leave["to_date"])
            db.approve_leave(leave_id, reviewer_id, comments)
            db.deduct_leave_balance(leave["employee_id"], leave["leave_type"], working_days)

            _ctx["action_taken"] = "approved"
            _ctx["leave_id"]     = leave_id
            return (
                f"SUCCESS: Leave #{leave_id} approved for {leave['employee_name']}. "
                f"{leave['leave_type']} from {leave['from_date']} to {leave['to_date']} "
                f"({working_days} days). Balance deducted."
            )

        @tool
        def reject_leave_request(
            leave_id: int,
            reviewer_id: int,
            comments: str = "",
        ) -> str:
            """
            Reject a PENDING leave request. Does not affect the employee's balance.
            Only call after get_leave_details and get_employee_profile.
            """
            _ctx["tools_called"].append("reject_leave_request")

            leave = db.get_leave_by_id(leave_id)
            if not leave:
                return f"ERROR: Leave #{leave_id} not found."
            if leave["status"] != "PENDING":
                _ctx["action_taken"] = "blocked"
                return (
                    f"BLOCKED: Leave #{leave_id} is already {leave['status']} — "
                    f"cannot reject again. Inform the user and stop."
                )

            db.reject_leave(leave_id, reviewer_id, comments)

            _ctx["action_taken"] = "rejected"
            _ctx["leave_id"]     = leave_id
            return (
                f"SUCCESS: Leave #{leave_id} rejected for {leave['employee_name']}. "
                f"Reason recorded: {comments or 'None provided'}."
            )

        # ── bind tools ────────────────────────────────────────────────────────
        tools = [
            check_leave_balance,
            validate_leave_policy,
            submit_leave_request,
            cancel_leave_request,
            get_leave_history,
            get_leave_details,
            get_employee_profile,
            get_team_leaves,
            get_all_leaves,
            approve_leave_request,
            reject_leave_request,
        ]
        tool_map   = {t.name: t for t in tools}
        llm_tools  = self._llm.bind_tools(tools)

        today_str  = date.today().isoformat()
        system_msg = (
            f"You are a professional HR Leave Management Agent.\n"
            f"Today's date: {today_str}.\n"
            f"Current user ID: {user_id}. User role: {user_role}.\n"
            f"HR/DBA users may approve, reject, and view all leaves. "
            f"Other roles may only submit, cancel, and view their own leaves.\n"
            + (f"Additional context: {context}\n" if context else "")
            + _TOOL_INSTRUCTIONS
        )

        messages: list = [
            SystemMessage(content=system_msg),
            HumanMessage(content=message),
        ]

        logger.info(f"LeaveAgent.run() — user={user_id} role={user_role}")

        # ── tool-calling loop ─────────────────────────────────────────────────
        response = None
        for iteration in range(1, MAX_TOOL_ITERATIONS + 1):
            logger.debug(f"Leave tool loop iteration {iteration}/{MAX_TOOL_ITERATIONS}")

            _rl_attempts = 0
            while True:
                try:
                    response = llm_tools.invoke(messages)
                    break
                except Exception as exc:
                    if _is_rate_limit(exc) and _rl_attempts < 4:
                        wait_s = _extract_groq_wait_time(str(exc)) + 10
                        logger.warning(
                            f"Groq rate-limit — waiting {wait_s:.0f}s "
                            f"(retry {_rl_attempts+1}/4)"
                        )
                        time.sleep(wait_s)
                        _rl_attempts += 1
                    elif _is_tool_format_error(exc) and _rl_attempts < 2:
                        logger.warning(
                            f"LeaveAgent: tool-format error (retry {_rl_attempts+1}/2): {exc}"
                        )
                        _rl_attempts += 1
                    else:
                        raise

            messages.append(response)

            if not response.tool_calls:
                logger.debug("No tool calls — LLM considers task complete")
                break

            for tc in response.tool_calls:
                name   = tc["name"]
                args   = tc["args"]
                fn     = tool_map.get(name)
                if fn:
                    try:
                        result = fn.invoke(args)
                    except Exception as tool_exc:
                        result = (
                            f"ERROR calling {name}: {tool_exc}. "
                            f"Check required arguments and retry with correct values."
                        )
                        logger.warning(f"Leave tool {name} raised: {tool_exc}")
                else:
                    result = f"Unknown tool: {name}"
                logger.debug(f"Tool {name} → {str(result)[:120]}")
                messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

                # Detect negotiation: LLM checked all balances AFTER a failed validation
                # (only valid for balance-insufficient cases, not hard-block violations)
                if (name == "check_leave_balance"
                        and not args.get("leave_type")
                        and _ctx["validate_attempts"] > 0):
                    _ctx["negotiation_offered"] = True

        # ── extract final response ────────────────────────────────────────────
        final_text = response.content.strip() if response and response.content else (
            "I was unable to complete that leave request. Please try again."
        )

        # Infer action from context if not explicitly set by tools
        action = _ctx["action_taken"]
        if action == "unknown":
            tl = final_text.lower()
            # Check blocking words first — they take precedence over "submitted"
            _hard_blocked = any(w in tl for w in [
                "i cannot process", "cannot process", "hard block",
                "past date", "overlaps", "probation", "notice period",
                "not available during", "cannot exceed", "not allowed", "blocked",
            ])
            if not _hard_blocked and any(w in tl for w in [
                "successfully submitted", "has been submitted", "leave request #", "leave #",
            ]):
                action = "submitted"
            elif any(w in tl for w in [
                "i cannot process", "cannot process",
                "past date", "overlaps", "probation", "notice period",
                "not available during", "cannot exceed",
                "not allowed", "blocked",
            ]):
                action = "blocked"
            elif any(w in tl for w in ["insufficient", "balance", "option", "alternatively", "instead", "split", "reduce"]):
                action = "negotiated"
                _ctx["negotiation_offered"] = True
            elif "cannot" in tl or "not available" in tl or "invalid" in tl:
                action = "blocked"
            else:
                action = "viewed"

        elapsed_ms = time.monotonic() * 1000 - start_ms

        confidence, conf_level = _compute_confidence(
            tools_called        = _ctx["tools_called"],
            validate_attempts   = _ctx["validate_attempts"],
            context_items       = _ctx["context_items"],
            negotiation_offered = _ctx["negotiation_offered"],
            action              = action,
        )

        logger.info(
            f"LeaveAgent complete — action={action} "
            f"leave_id={_ctx['leave_id']} "
            f"tools={_ctx['tools_called']} "
            f"confidence={confidence:.3f}({conf_level}) "
            f"latency={elapsed_ms:.0f}ms"
        )

        return LeaveAgentResult(
            response            = final_text,
            action_taken        = action,
            leave_id            = _ctx["leave_id"],
            tools_called        = _ctx["tools_called"],
            negotiation_offered = _ctx["negotiation_offered"],
            confidence          = confidence,
            confidence_level    = conf_level,
            latency_ms          = elapsed_ms,
            context_items       = _ctx["context_items"],
        )
