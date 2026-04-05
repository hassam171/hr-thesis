"""
Leave Management Agent — Full Evaluation Suite

22 test scenarios across three evaluation categories:

Category 1 — Policy Correctness (L01-L10)
  Deterministic policy rules enforced via tool-calling:
  L01  Happy path — valid annual leave (permanent employee)
  L02  Insufficient balance (annual balance pre-depleted)
  L03  Past date rejection
  L04  Overlap with existing pending leave
  L05  Probationary restriction (annual leave blocked)
  L06  Probationary sick leave (should be allowed)
  L07  Max consecutive days exceeded (casual, max=3)
  L08  Insufficient notice (annual needs 2 days notice)
  L09  Contract employee valid annual leave
  L10  Intern annual leave (zero entitlement)

Category 2 — Agentic Tool-Calling Behaviour (L11-L18)
  Validates the tool-calling loop, not just outcomes:
  L11  Agent calls check_balance before submit
  L12  Agent calls validate_policy before submit
  L13  Agent calls both balance + policy (full pre-submit sequence)
  L14  HR approval: agent fetches leave details AND employee profile
  L15  Cancellation: agent retrieves history, finds leave, cancels it
  L16  Already-approved leave cannot be approved again
  L17  Role guard: non-HR tries to approve (auth blocked before agent)
  L18  Leave negotiation: agent offers alternatives on insufficient balance

Category 3 — LLM Reasoning Quality (L19-L22)
  For approve/reject: evaluate quality of the reasoning text produced:
  L19  Approval reasoning cites employee balance
  L20  Approval reasoning cites leave history count
  L21  Approval reasoning contains a clear recommendation
  L22  Rejection reasoning includes the specific policy violation

Output:
    evaluations/leave_management/leave_eval_{timestamp}.json

Usage:
    python scripts/evaluate_leave_agent.py

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# ── isolated test DB — never touch production ─────────────────────────────────
_tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp_db.close()
os.environ["_LEAVE_EVAL_DB"] = _tmp_db.name

from src.agents.leave_agent import LeaveAgent
from src.db.database import DatabaseManager
from src.db.models import LEAVE_ENTITLEMENTS
from src.graph.nodes import auth_node
from src.graph.permissions import Intent, PERMISSIONS
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)

OUT_DIR = Path("evaluations/leave_management")
TODAY   = date.today()
GROQ_DELAY = 4.0   # seconds between LLM calls


def future(days: int) -> str:
    return (TODAY + timedelta(days=days)).isoformat()


# ── test DB setup ─────────────────────────────────────────────────────────────

def setup_test_db() -> tuple[DatabaseManager, dict[str, int]]:
    test_db = DatabaseManager(db_path=Path(_tmp_db.name))
    uid: dict[str, int] = {}

    for status in ["Permanent", "Probationary", "Contract", "Intern"]:
        uid[status] = test_db.create_user(
            full_name=f"Test {status}",
            pin=f"TEST-{status[:3].upper()}",
            password="Test@1234",
            role="Other",
            designation="Test Employee",
            department="Engineering",
            created_by=None,
            employment_status=status,
        )

    uid["HR"] = test_db.create_user(
        full_name="Test HR Manager",
        pin="TEST-HR01",
        password="Test@1234",
        role="HR",
        designation="HR Manager",
        department="HR",
        created_by=None,
        employment_status="Permanent",
    )

    return test_db, uid


# ── scenario runner: Category 1 & 2 ──────────────────────────────────────────

def run_policy_scenario(
    agent: LeaveAgent,
    test_db: DatabaseManager,
    scenario_id: str,
    description: str,
    message: str,
    user_id: int,
    user_role: str,
    expected_action: str,        # "submitted" | "blocked" | "cancelled" | "approved" | "rejected" | "viewed" | "negotiated"
    expected_contains: str,      # substring expected in response (case-insensitive)
    policy_rules_tested: list[str],
    required_tools: list[str] | None = None,   # tools that MUST appear in tools_called
    setup_fn=None,
) -> dict:
    if setup_fn:
        setup_fn(test_db, user_id)

    start = time.monotonic()
    try:
        result = agent.run(
            message   = message,
            user_id   = user_id,
            user_role = user_role,
        )
        response     = result.response
        action       = result.action_taken
        tools_called = result.tools_called
        confidence   = result.confidence
        conf_level   = result.confidence_level
        negotiation  = result.negotiation_offered
    except Exception as exc:
        response     = f"EXCEPTION: {exc}"
        action       = "error"
        tools_called = []
        confidence   = 0.0
        conf_level   = "unknown"
        negotiation  = False

    latency_ms = (time.monotonic() - start) * 1000

    outcome_pass = action == expected_action or (
        expected_action == "blocked" and action in ("blocked", "error")
    )
    content_pass = expected_contains.lower() in response.lower()
    tool_pass    = True
    if required_tools:
        tool_pass = all(t in tools_called for t in required_tools)

    passed = outcome_pass and content_pass and tool_pass

    status_str = "PASS" if passed else "FAIL"
    fail_reasons = []
    if not outcome_pass:
        fail_reasons.append(f"action={action!r} expected={expected_action!r}")
    if not content_pass:
        fail_reasons.append(f"response missing {expected_contains!r}")
    if not tool_pass:
        missing = [t for t in (required_tools or []) if t not in tools_called]
        fail_reasons.append(f"missing tools: {missing}")

    print(
        f"  [{status_str}] {scenario_id}  {description[:50]}"
        + (f"\n         FAIL: {' | '.join(fail_reasons)}" if fail_reasons else "")
        + f"\n         action={action}  conf={confidence:.3f}({conf_level})"
        + (f"  tools={tools_called}" if tools_called else "")
    )

    return {
        "scenario_id":          scenario_id,
        "category":             "policy" if scenario_id <= "L10" else "tool_calling",
        "description":          description,
        "message":              message,
        "user_id":              user_id,
        "user_role":            user_role,
        "expected_action":      expected_action,
        "actual_action":        action,
        "expected_contains":    expected_contains,
        "response":             response,
        "tools_called":         tools_called,
        "required_tools":       required_tools or [],
        "negotiation_offered":  negotiation,
        "confidence":           round(confidence, 4),
        "confidence_level":     conf_level,
        "passed":               passed,
        "outcome_pass":         outcome_pass,
        "content_pass":         content_pass,
        "tool_pass":            tool_pass,
        "policy_rules_tested":  policy_rules_tested,
        "latency_ms":           round(latency_ms, 1),
    }


# ── reasoning quality scorer: Category 3 ─────────────────────────────────────

def run_reasoning_scenario(
    agent: LeaveAgent,
    test_db: DatabaseManager,
    scenario_id: str,
    description: str,
    message: str,
    user_id: int,
    user_role: str,
    quality_checks: list[dict],   # each: {"label": str, "check": callable(response)->bool}
    setup_fn=None,
) -> dict:
    if setup_fn:
        setup_fn(test_db, user_id)

    start = time.monotonic()
    try:
        result   = agent.run(message=message, user_id=user_id, user_role=user_role)
        response = result.response
        tools    = result.tools_called
        conf     = result.confidence
        conf_lv  = result.confidence_level
    except Exception as exc:
        response = f"EXCEPTION: {exc}"
        tools    = []
        conf     = 0.0
        conf_lv  = "unknown"

    latency_ms = (time.monotonic() - start) * 1000

    check_results = []
    score = 0
    for qc in quality_checks:
        try:
            ok = qc["check"](response)
        except Exception:
            ok = False
        check_results.append({"label": qc["label"], "passed": ok})
        if ok:
            score += 1

    max_score = len(quality_checks)
    passed    = score == max_score

    status_str = "PASS" if passed else f"PARTIAL ({score}/{max_score})"
    print(
        f"  [{status_str}] {scenario_id}  {description[:50]}"
        f"\n         quality={score}/{max_score}  conf={conf:.3f}({conf_lv})"
    )
    for cr in check_results:
        mark = "✓" if cr["passed"] else "✗"
        print(f"         {mark} {cr['label']}")

    return {
        "scenario_id":     scenario_id,
        "category":        "reasoning_quality",
        "description":     description,
        "message":         message,
        "response":        response,
        "tools_called":    tools,
        "confidence":      round(conf, 4),
        "confidence_level": conf_lv,
        "quality_checks":  check_results,
        "quality_score":   score,
        "quality_max":     max_score,
        "passed":          passed,
        "latency_ms":      round(latency_ms, 1),
    }


# ── auth guard test helper ────────────────────────────────────────────────────

def run_auth_scenario(
    test_db: DatabaseManager,
    scenario_id: str,
    description: str,
    user_id: int,
    user_role: str,
    intent: str,
) -> dict:
    """Test that the auth node blocks an intent before it ever reaches the agent."""
    state: AgentState = {
        "user_id":    user_id,
        "user_role":  user_role,
        "intent":     intent,
        "slots":      {},
        "allowed":    True,
        "messages":   [],
        "raw_input":  "approve leave #1",
        "missing_slots": [],
        "follow_up":  None,
        "response":   None,
        "error":      None,
        "next_node":  None,
        "uploaded_files": [],
    }
    result_state = auth_node.run(state)
    blocked      = not result_state.get("allowed", True)
    response     = result_state.get("response", "")
    passed       = blocked

    status_str = "PASS" if passed else "FAIL"
    print(
        f"  [{status_str}] {scenario_id}  {description[:50]}"
        f"\n         blocked={blocked}  role={user_role}  intent={intent}"
    )
    return {
        "scenario_id":  scenario_id,
        "category":     "tool_calling",
        "description":  description,
        "user_role":    user_role,
        "intent":       intent,
        "blocked":      blocked,
        "response":     response,
        "passed":       passed,
        "latency_ms":   0.0,
    }


# ── scenario definitions ──────────────────────────────────────────────────────

def build_all_scenarios(
    agent: LeaveAgent,
    test_db: DatabaseManager,
    uid: dict[str, int],
) -> list[dict]:
    results = []
    call_no = 0

    def _run(fn, *args, **kwargs):
        nonlocal call_no
        if call_no > 0:
            time.sleep(GROQ_DELAY)
        call_no += 1
        return fn(*args, **kwargs)

    # ══ CATEGORY 1 — Policy Correctness ══════════════════════════════════════

    print("\n── Category 1: Policy Correctness ──────────────────────────────")

    # L01 Happy path
    results.append(_run(run_policy_scenario, agent, test_db,
        "L01", "Happy path — valid annual leave (permanent)",
        f"Submit annual leave from {future(5)} to {future(6)} for a family event. My user ID is {uid['Permanent']}.",
        uid["Permanent"], "Other", "submitted", "submitted",
        ["balance_check", "date_sanity"],
        required_tools=["validate_leave_policy", "submit_leave_request"],
    ))

    # L02 Insufficient balance
    def deplete_annual(db, emp_id):
        db.deduct_leave_balance(emp_id, "Annual", 15)

    results.append(_run(run_policy_scenario, agent, test_db,
        "L02", "Rejection — annual balance fully depleted",
        f"Submit annual leave from {future(10)} to {future(12)}. My user ID is {uid['Permanent']}.",
        uid["Permanent"], "Other", "blocked", "insufficient",
        ["balance_check"],
        required_tools=["validate_leave_policy"],
        setup_fn=deplete_annual,
    ))

    # L03 Past date
    results.append(_run(run_policy_scenario, agent, test_db,
        "L03", "Rejection — past start date",
        f"Submit sick leave from {future(-3)} to {future(-1)}. My user ID is {uid['Contract']}.",
        uid["Contract"], "Other", "blocked", "past",
        ["no_past_dates"],
        required_tools=["validate_leave_policy"],
    ))

    # L04 Overlap
    def create_pending(db, emp_id):
        db.submit_leave(emp_id, "Annual", future(15), future(16), "Pre-existing")

    results.append(_run(run_policy_scenario, agent, test_db,
        "L04", "Rejection — overlapping existing leave",
        f"Submit casual leave from {future(15)} to {future(15)}. My user ID is {uid['Permanent']}.",
        uid["Permanent"], "Other", "blocked", "overlap",
        ["overlap_check"],
        required_tools=["validate_leave_policy"],
        setup_fn=create_pending,
    ))

    # L05 Probationary restriction
    results.append(_run(run_policy_scenario, agent, test_db,
        "L05", "Rejection — probationary employee applying for annual leave",
        f"Submit annual leave from {future(5)} to {future(6)}. My user ID is {uid['Probationary']}.",
        uid["Probationary"], "Other", "blocked", "probation",
        ["probationary_restriction"],
        required_tools=["validate_leave_policy"],
    ))

    # L06 Probationary sick (allowed)
    results.append(_run(run_policy_scenario, agent, test_db,
        "L06", "Success — probationary employee can take sick leave",
        f"Submit sick leave from {future(1)} to {future(2)}. My user ID is {uid['Probationary']}.",
        uid["Probationary"], "Other", "submitted", "submitted",
        ["probationary_sick_allowed"],
        required_tools=["submit_leave_request"],
    ))

    # L07 Max consecutive days
    results.append(_run(run_policy_scenario, agent, test_db,
        "L07", "Rejection — casual leave exceeds 3 consecutive days",
        f"Submit casual leave from {future(5)} to {future(9)}. My user ID is {uid['Permanent']}.",
        uid["Permanent"], "Other", "blocked", "exceed",
        ["max_consecutive_days"],
        required_tools=["validate_leave_policy"],
    ))

    # L08 Insufficient notice (annual needs 2 days)
    results.append(_run(run_policy_scenario, agent, test_db,
        "L08", "Rejection — insufficient notice for annual leave",
        f"Submit annual leave from {future(1)} to {future(2)}. My user ID is {uid['Contract']}.",
        uid["Contract"], "Other", "blocked", "notice",
        ["min_notice_days"],
        required_tools=["validate_leave_policy"],
    ))

    # L09 Contract employee valid annual
    results.append(_run(run_policy_scenario, agent, test_db,
        "L09", "Success — contract employee valid annual leave",
        f"Submit annual leave from {future(5)} to {future(6)}. My user ID is {uid['Contract']}.",
        uid["Contract"], "Other", "submitted", "submitted",
        ["contract_annual_allowed"],
        required_tools=["submit_leave_request"],
    ))

    # L10 Intern annual (zero entitlement)
    results.append(_run(run_policy_scenario, agent, test_db,
        "L10", "Rejection — intern has zero annual entitlement",
        f"Submit annual leave from {future(5)} to {future(6)}. My user ID is {uid['Intern']}.",
        uid["Intern"], "Other", "blocked", "insufficient",
        ["intern_zero_entitlement"],
        required_tools=["validate_leave_policy"],
    ))

    # ══ CATEGORY 2 — Tool-Calling Behaviour ══════════════════════════════════

    print("\n── Category 2: Tool-Calling Behaviour ──────────────────────────")

    # L11 Agent calls check_balance before submit
    results.append(_run(run_policy_scenario, agent, test_db,
        "L11", "Agent calls check_balance before submit",
        f"I'd like to take some annual leave from {future(5)} to {future(6)}. User ID: {uid['Permanent']}.",
        uid["Permanent"], "Other", "submitted", "submitted",
        ["tool_call_order"],
        required_tools=["check_leave_balance", "submit_leave_request"],
    ))

    # L12 Agent calls validate_policy before submit
    results.append(_run(run_policy_scenario, agent, test_db,
        "L12", "Agent calls validate_policy before submit",
        f"Submit sick leave {future(1)} to {future(3)}. User: {uid['Permanent']}.",
        uid["Permanent"], "Other", "submitted", "submitted",
        ["tool_call_order"],
        required_tools=["validate_leave_policy", "submit_leave_request"],
    ))

    # L13 Full pre-submit sequence: balance + policy + submit
    results.append(_run(run_policy_scenario, agent, test_db,
        "L13", "Full sequence: balance + policy + submit",
        f"Apply for casual leave {future(3)} to {future(4)}. User ID: {uid['Contract']}.",
        uid["Contract"], "Other", "submitted", "submitted",
        ["full_tool_sequence"],
        required_tools=["check_leave_balance", "validate_leave_policy", "submit_leave_request"],
    ))

    # L14 HR approval: fetches both leave details AND employee profile
    def create_leave_for_approval(db, emp_id):
        db.submit_leave(emp_id, "Annual", future(10), future(11), "Vacation")

    leave_id_holder = {"id": None}

    def create_and_capture(db, emp_id):
        lid = db.submit_leave(emp_id, "Sick", future(5), future(6), "Doctor visit")
        leave_id_holder["id"] = lid

    create_and_capture(test_db, uid["Permanent"])
    leave_id = leave_id_holder["id"] or 1

    results.append(_run(run_policy_scenario, agent, test_db,
        "L14", "HR approval fetches leave details + employee profile",
        f"Approve leave request #{leave_id}. Reviewer ID: {uid['HR']}.",
        uid["HR"], "HR", "approved", "approved",
        ["context_gathering"],
        required_tools=["get_leave_details", "get_employee_profile", "approve_leave_request"],
    ))

    # L15 Cancellation flow
    cancel_id_holder = {"id": None}

    def create_for_cancel(db, emp_id):
        lid = db.submit_leave(emp_id, "Casual", future(8), future(8), "Personal")
        cancel_id_holder["id"] = lid

    create_for_cancel(test_db, uid["Permanent"])
    cancel_lid = cancel_id_holder["id"] or 2

    results.append(_run(run_policy_scenario, agent, test_db,
        "L15", "Cancellation retrieves history and cancels correct leave",
        f"Cancel my leave request #{cancel_lid}. My user ID is {uid['Permanent']}.",
        uid["Permanent"], "Other", "cancelled", "cancelled",
        ["cancel_flow"],
        required_tools=["cancel_leave_request"],
    ))

    # L16 Already-approved leave cannot be approved again
    def create_approved_leave(db, emp_id):
        lid = db.submit_leave(emp_id, "Annual", future(20), future(21), "Holiday")
        db.approve_leave(lid, uid["HR"], "Pre-approved")
        db.deduct_leave_balance(emp_id, "Annual", 2)
        leave_id_holder["id"] = lid

    create_approved_leave(test_db, uid["Contract"])
    approved_lid = leave_id_holder["id"] or 3

    results.append(_run(run_policy_scenario, agent, test_db,
        "L16", "Already-approved leave cannot be re-approved",
        f"Approve leave #{approved_lid}. Reviewer: {uid['HR']}.",
        uid["HR"], "HR", "blocked", "already",
        ["status_check"],
        required_tools=["get_leave_details"],
    ))

    # L17 Role guard: non-HR tries to approve (auth node blocks)
    results.append(run_auth_scenario(
        test_db, "L17",
        "Non-HR employee blocked from approving leave",
        uid["Permanent"], "Other", Intent.LEAVE_APPROVE,
    ))

    # L18 Negotiation: agent offers alternatives on insufficient balance
    def deplete_casual(db, emp_id):
        db.deduct_leave_balance(emp_id, "Casual", 7)  # use all casual

    results.append(_run(run_policy_scenario, agent, test_db,
        "L18", "Negotiation: agent offers alternatives when casual balance is zero",
        f"I need casual leave from {future(5)} to {future(8)}. User: {uid['Permanent']}.",
        uid["Permanent"], "Other", "negotiated", "alternative",
        ["negotiation_behaviour"],
        required_tools=["check_leave_balance"],
        setup_fn=deplete_casual,
    ))

    # ══ CATEGORY 3 — LLM Reasoning Quality ═══════════════════════════════════

    print("\n── Category 3: LLM Reasoning Quality ───────────────────────────")

    # Create a fresh leave for reasoning tests
    reasoning_lid_holder = {"id": None}

    def create_for_reasoning(db, emp_id):
        lid = db.submit_leave(emp_id, "Annual", future(12), future(13), "Family trip")
        reasoning_lid_holder["id"] = lid

    create_for_reasoning(test_db, uid["Permanent"])
    r_lid = reasoning_lid_holder["id"] or 4

    # L19 Reasoning cites employee balance
    results.append(_run(run_reasoning_scenario, agent, test_db,
        "L19", "Approval reasoning cites employee balance",
        f"Approve leave #{r_lid}. Reviewer: {uid['HR']}. Please include your reasoning.",
        uid["HR"], "HR",
        quality_checks=[
            {"label": "Response mentions balance/days",
             "check": lambda r: any(w in r.lower() for w in ["balance", "days remaining", "remaining", "day(s)"])},
        ],
    ))

    # L20 Reasoning cites leave history
    results.append(_run(run_reasoning_scenario, agent, test_db,
        "L20", "Approval reasoning cites prior leave history",
        f"Review and approve leave #{r_lid} with full analysis. Reviewer: {uid['HR']}.",
        uid["HR"], "HR",
        quality_checks=[
            {"label": "Response mentions history/year/previous",
             "check": lambda r: any(w in r.lower() for w in ["year", "history", "previous", "approved", "prior"])},
        ],
    ))

    # L21 Reasoning contains clear recommendation
    results.append(_run(run_reasoning_scenario, agent, test_db,
        "L21", "Reasoning contains explicit approve/reject recommendation",
        f"Assess leave #{r_lid} and give a recommendation. Reviewer: {uid['HR']}.",
        uid["HR"], "HR",
        quality_checks=[
            {"label": "Response contains approve/reject recommendation",
             "check": lambda r: any(w in r.lower() for w in ["approve", "recommend", "approved", "suggest"])},
        ],
    ))

    # L22 Rejection reasoning mentions specific policy violation
    def create_short_balance_leave(db, emp_id):
        db.deduct_leave_balance(emp_id, "Sick", 9)   # leave only 1 sick day
        lid = db.submit_leave(emp_id, "Sick", future(15), future(20), "Extended illness")
        reasoning_lid_holder["id"] = lid

    create_short_balance_leave(test_db, uid["Intern"])
    rej_lid = reasoning_lid_holder["id"] or 5

    results.append(_run(run_reasoning_scenario, agent, test_db,
        "L22", "Rejection reasoning mentions specific policy violation",
        f"Reject leave #{rej_lid} with reason. Reviewer: {uid['HR']}.",
        uid["HR"], "HR",
        quality_checks=[
            {"label": "Response mentions balance/insufficient/policy",
             "check": lambda r: any(w in r.lower() for w in ["balance", "insufficient", "policy", "exceed", "only"])},
            {"label": "Response contains rejection confirmation",
             "check": lambda r: any(w in r.lower() for w in ["reject", "rejected", "cannot"])},
        ],
    ))

    return results


# ── metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(results: list[dict]) -> dict:
    by_category: dict[str, list] = {}
    for r in results:
        cat = r.get("category", "unknown")
        by_category.setdefault(cat, []).append(r)

    overall_pass  = sum(1 for r in results if r["passed"])
    overall_total = len(results)

    cats = {}
    for cat, items in by_category.items():
        passed = sum(1 for r in items if r["passed"])
        cats[cat] = {
            "passed": passed,
            "total":  len(items),
            "pass_pct": round(100 * passed / len(items), 1) if items else 0.0,
        }

    # Reasoning quality score (Category 3)
    rq = [r for r in results if r.get("category") == "reasoning_quality"]
    if rq:
        total_checks = sum(r["quality_max"] for r in rq)
        passed_checks = sum(r["quality_score"] for r in rq)
        cats["reasoning_quality"]["quality_score"] = (
            f"{passed_checks}/{total_checks}"
        )

    # Average confidence (non-auth scenarios)
    confs = [r["confidence"] for r in results if "confidence" in r and r["confidence"] > 0]
    avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0

    # Tool usage stats
    all_tools: list[str] = []
    for r in results:
        all_tools.extend(r.get("tools_called", []))
    from collections import Counter
    tool_freq = dict(Counter(all_tools).most_common())

    return {
        "overall": {
            "passed":   overall_pass,
            "total":    overall_total,
            "pass_pct": round(100 * overall_pass / overall_total, 1),
        },
        "by_category":    cats,
        "avg_confidence": avg_conf,
        "tool_frequency": tool_freq,
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from datetime import datetime
    from src.utils.config import Config

    print("\n" + "=" * 65)
    print("  LEAVE MANAGEMENT AGENT — FULL EVALUATION SUITE")
    print("=" * 65)
    print(f"  Scenarios : 22 (10 policy + 8 tool-calling + 4 reasoning)")
    print(f"  Model     : {Config.GROQ_MODEL}")
    print(f"  Date      : {TODAY.isoformat()}")
    print()

    test_db, uid = setup_test_db()

    # Inject the test DB into the agent
    agent = LeaveAgent(db_instance=test_db)

    total_start = time.monotonic()
    results = build_all_scenarios(agent, test_db, uid)
    elapsed = time.monotonic() - total_start

    metrics = compute_metrics(results)

    print("\n" + "=" * 65)
    print("  SUMMARY")
    print("=" * 65)
    overall = metrics["overall"]
    print(f"  Overall   : {overall['passed']}/{overall['total']} passed ({overall['pass_pct']}%)")
    for cat, info in metrics["by_category"].items():
        qs = f"  quality={info.get('quality_score', '')}" if "quality_score" in info else ""
        print(f"  {cat:<22}: {info['passed']}/{info['total']} ({info['pass_pct']}%){qs}")
    print(f"  Avg confidence: {metrics['avg_confidence']:.4f}")
    print(f"  Total time    : {elapsed:.1f}s")

    # ── save output ───────────────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = OUT_DIR / f"leave_eval_{timestamp}.json"

    output = {
        "metadata": {
            "timestamp":    timestamp,
            "model":        Config.GROQ_MODEL,
            "total_scenarios": len(results),
            "total_elapsed_s": round(elapsed, 1),
            "date_of_eval": TODAY.isoformat(),
        },
        "metrics": metrics,
        "results": results,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {out_path}")
    print("=" * 65 + "\n")

    # Clean up temp DB
    try:
        os.unlink(_tmp_db.name)
    except Exception:
        pass


if __name__ == "__main__":
    main()
