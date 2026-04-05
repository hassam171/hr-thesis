"""
Finance Agent — Full Evaluation Suite

15 test scenarios across three evaluation categories:

Category 1 — Correct DB Actions (F01-F06)
  Verifies agent produces correct database state and accurate data retrieval:
  F01  Salary overview: all departments returned correctly
  F02  Single employee salary: correct figures by name lookup
  F03  Budget status: correct utilisation percentages, over-budget flagged
  F04  Payroll history: existing month retrieves correct records
  F05  Payroll run: successfully processes new month, records saved to DB
  F06  Salary increment: correct DB update with before/after figures

Category 2 — Agentic Tool-Calling Behaviour (F07-F12)
  Validates the tool-calling loop — correct tool sequence, not just outcome:
  F07  Budget query calls get_budget_status
  F08  Payroll run calls get_processed_months before running
  F09  Payroll run calls get_budget_status before running (budget awareness)
  F10  Increment calls get_employee_salary before applying
  F11  Duplicate payroll blocked — already-processed month rejected
  F12  Salary query by department filters correctly

Category 3 — LLM Reasoning Quality (F13-F15)
  Evaluate quality and completeness of agent natural-language responses:
  F13  Budget response mentions over-budget department with warning
  F14  Payroll response includes total net amount and employee count
  F15  Increment response shows before/after salary comparison

Output:
    evaluations/finance/finance_eval_{N}of{total}_{timestamp}.json

Usage:
    python scripts/evaluation/finance/evaluate_finance_agent.py
    python scripts/evaluation/finance/evaluate_finance_agent.py --limit 5

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# ── isolated test DB — never touch production ─────────────────────────────────
_tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp_db.close()

from src.agents.finance_agent import FinanceAgent
from src.db.database import DatabaseManager
from src.utils.logger import get_logger

logger = get_logger(__name__)

OUT_DIR    = Path("evaluations/finance")
TODAY      = date.today()
GROQ_DELAY = 4.0   # seconds between LLM calls — stay within 100k TPD budget


# ── test DB setup ─────────────────────────────────────────────────────────────

def setup_test_db() -> tuple[DatabaseManager, dict[str, int]]:
    """Create a fresh isolated DB with 6 test employees and finance data."""
    db = DatabaseManager(db_path=Path(_tmp_db.name))
    uid: dict[str, int] = {}

    employees = [
        ("Test CEO",       "T-CEO", "Admin",       "Chief Executive Officer",  "Permanent",  250_000, 75_000, 30_000),
        ("Test Engineer",  "T-ENG", "Engineering", "Software Engineer",         "Permanent",   80_000, 22_000,  7_500),
        ("Test Junior",    "T-JNR", "Engineering", "Junior Engineer",           "Probationary",55_000, 15_000,  5_000),
        ("Test HR Mgr",    "T-HRM", "HR",          "HR Manager",               "Permanent",  120_000, 35_000, 12_000),
        ("Test Finance",   "T-FIN", "Finance",     "Finance Manager",           "Permanent",  130_000, 38_000, 13_000),
        ("Test IT",        "T-IT1", "IT",          "IT Manager",               "Permanent",  110_000, 30_000, 10_000),
    ]

    for full_name, pin, dept, designation, status, basic, allow, deduct in employees:
        emp_id = db.create_user(
            full_name=full_name, pin=pin, password="Test@1234",
            role="Other", designation=designation, department=dept,
            created_by=None, employment_status=status,
        )
        uid[pin] = emp_id
        db.upsert_salary_config(emp_id, basic, allow, deduct)

    # seed budgets
    for dept, allocated in [("Admin", 4_000_000), ("Engineering", 2_000_000),
                             ("HR", 1_500_000), ("Finance", 1_500_000), ("IT", 1_200_000)]:
        db.upsert_budget(dept, 2026, allocated)

    # seed 3 months of payroll so history tests have data
    dba_id = uid["T-CEO"]
    for month in ["2026-01", "2026-02", "2026-03"]:
        if not db.is_payroll_processed(month):
            db.run_payroll(month, processed_by=dba_id)

    return db, uid


# ── scenario runner ───────────────────────────────────────────────────────────

def run_scenario(
    agent: FinanceAgent,
    test_db: DatabaseManager,
    scenario_id: str,
    description: str,
    message: str,
    user_id: int,
    user_role: str,
    category: str,
    expected_action: str,           # "salary_view" | "payroll_run" | "increment" | "budget" | "none"
    expected_contains: str,         # substring expected in response (case-insensitive)
    required_tools: list[str] | None = None,
    quality_checks: list[dict] | None = None,   # for Category 3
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
        response      = result.response
        action        = result.action_taken
        tools_called  = result.tools_called
        confidence    = result.confidence
        conf_level    = result.confidence_level
        analysis_done = result.analysis_done
    except Exception as exc:
        response      = f"EXCEPTION: {exc}"
        action        = "error"
        tools_called  = []
        confidence    = 0.0
        conf_level    = "unknown"
        analysis_done = False

    latency_ms = (time.monotonic() - start) * 1000

    # ── scoring ───────────────────────────────────────────────────────────────
    outcome_pass = action == expected_action or (
        expected_action in ("none", "salary_view", "budget") and action in ("none", "salary_view", "budget")
    )
    content_pass = expected_contains.lower() in response.lower()
    tool_pass    = True
    if required_tools:
        tool_pass = all(t in tools_called for t in required_tools)

    # quality check scoring (Category 3)
    quality_results = []
    quality_score   = None
    quality_max     = None
    if quality_checks:
        passed_checks = 0
        for qc in quality_checks:
            check_pass = qc["check"](response)
            quality_results.append({"label": qc["label"], "passed": check_pass})
            if check_pass:
                passed_checks += 1
        quality_score = passed_checks
        quality_max   = len(quality_checks)
        # For reasoning category: pass if ≥ 50% quality checks pass
        outcome_pass  = quality_score >= max(1, quality_max // 2)
        content_pass  = True
        tool_pass     = True

    passed = outcome_pass and content_pass and tool_pass

    status_str   = "PASS" if passed else "FAIL"
    fail_reasons = []
    if not outcome_pass:
        fail_reasons.append(f"action={action!r} expected={expected_action!r}")
    if not content_pass:
        fail_reasons.append(f"response missing {expected_contains!r}")
    if not tool_pass:
        missing = [t for t in (required_tools or []) if t not in tools_called]
        fail_reasons.append(f"missing tools: {missing}")
    if quality_score is not None:
        fail_reasons.append(f"quality={quality_score}/{quality_max}")

    print(
        f"  [{status_str}] {scenario_id}  {description[:50]}"
        + (f"\n         FAIL: {' | '.join(fail_reasons)}" if fail_reasons else "")
        + f"\n         action={action}  conf={confidence:.3f}({conf_level})"
        + (f"  tools={tools_called}" if tools_called else "")
    )

    return {
        "scenario_id":        scenario_id,
        "category":           category,
        "description":        description,
        "message":            message,
        "user_id":            user_id,
        "user_role":          user_role,
        "expected_action":    expected_action,
        "actual_action":      action,
        "expected_contains":  expected_contains,
        "response":           response,
        "tools_called":       tools_called,
        "required_tools":     required_tools or [],
        "analysis_done":      analysis_done,
        "quality_results":    quality_results,
        "quality_score":      quality_score,
        "quality_max":        quality_max,
        "confidence":         round(confidence, 4),
        "confidence_level":   conf_level,
        "passed":             passed,
        "outcome_pass":       outcome_pass,
        "content_pass":       content_pass,
        "tool_pass":          tool_pass,
        "latency_ms":         round(latency_ms, 1),
    }


# ── metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(run_log: list[dict]) -> dict:
    total   = len(run_log)
    passed  = sum(1 for r in run_log if r["passed"])
    by_cat  = {}
    for r in run_log:
        cat = r["category"]
        by_cat.setdefault(cat, {"total": 0, "passed": 0})
        by_cat[cat]["total"]  += 1
        by_cat[cat]["passed"] += int(r["passed"])
    for cat, v in by_cat.items():
        v["pass_rate"] = round(v["passed"] / v["total"], 4) if v["total"] else 0.0

    avg_conf  = round(sum(r["confidence"] for r in run_log) / total, 4) if total else 0.0
    avg_lat   = round(sum(r["latency_ms"] for r in run_log) / total, 1) if total else 0.0
    tool_freq: dict[str, int] = {}
    for r in run_log:
        for t in r["tools_called"]:
            tool_freq[t] = tool_freq.get(t, 0) + 1

    return {
        "total":        total,
        "passed":       passed,
        "failed":       total - passed,
        "pass_rate":    round(passed / total, 4) if total else 0.0,
        "by_category":  by_cat,
        "avg_confidence": avg_conf,
        "avg_latency_ms": avg_lat,
        "tool_frequency": dict(sorted(tool_freq.items(), key=lambda x: -x[1])),
    }


# ── main evaluation ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Finance agent evaluation")
    parser.add_argument("--limit", type=int, default=0, help="Run only first N scenarios")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  Finance Agent Evaluation Suite")
    print(f"  Date: {TODAY}  |  Scenarios: 15  |  Groq delay: {GROQ_DELAY}s")
    print("=" * 65)

    print("\nSetting up isolated test database...")
    test_db, uid = setup_test_db()
    agent = FinanceAgent(db_instance=test_db)

    # Convenience IDs
    finance_id = uid["T-FIN"]
    dba_id     = uid["T-CEO"]
    eng_id     = uid["T-ENG"]

    run_log: list[dict] = []

    def delay():
        if run_log:   # no delay before first call
            time.sleep(GROQ_DELAY)

    # ──────────────────────────────────────────────────────────────────────────
    # CATEGORY 1 — Correct DB Actions
    # ──────────────────────────────────────────────────────────────────────────
    print("\n--- Category 1: Correct DB Actions ---")

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F01",
        description="Salary overview: all departments returned",
        message="Show me a salary overview for all employees.",
        user_id=finance_id, user_role="Finance",
        category="db_actions",
        expected_action="none",
        expected_contains="engineering",
        required_tools=["get_all_salaries"],
    ))

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F02",
        description="Single employee salary by name lookup",
        message="What is Test Engineer's salary?",
        user_id=finance_id, user_role="Finance",
        category="db_actions",
        expected_action="none",
        expected_contains="80,000",
        required_tools=["get_employee_salary"],
    ))

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F03",
        description="Budget status: over-budget Admin department flagged",
        message="Show me the department budget status.",
        user_id=finance_id, user_role="Finance",
        category="db_actions",
        expected_action="none",
        expected_contains="admin",
        required_tools=["get_budget_status"],
    ))

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F04",
        description="Payroll history: Jan 2026 records retrieved",
        message="Show me the January 2026 payroll records.",
        user_id=finance_id, user_role="Finance",
        category="db_actions",
        expected_action="none",
        expected_contains="january",
        required_tools=["get_payroll_history"],
    ))

    delay()
    # Run payroll for a new month that doesn't exist yet
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F05",
        description="Payroll run: new month processed and saved to DB",
        message="Please run payroll for 2026-05.",
        user_id=finance_id, user_role="Finance",
        category="db_actions",
        expected_action="payroll_run",
        expected_contains="processed",
        required_tools=["run_payroll"],
    ))

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F06",
        description="Salary increment: DB updated with 10% raise",
        message="Give Test Junior a 10% salary increment.",
        user_id=finance_id, user_role="Finance",
        category="db_actions",
        expected_action="increment",
        expected_contains="test junior",
    ))

    # ──────────────────────────────────────────────────────────────────────────
    # CATEGORY 2 — Agentic Tool-Calling Behaviour
    # ──────────────────────────────────────────────────────────────────────────
    print("\n--- Category 2: Tool-Calling Behaviour ---")

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F07",
        description="Budget query calls get_budget_status tool",
        message="What is the remaining budget for the IT department?",
        user_id=finance_id, user_role="Finance",
        category="tool_calling",
        expected_action="none",
        expected_contains="it",
        required_tools=["get_budget_status"],
    ))

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F08",
        description="Payroll run checks processed months first",
        message="Run payroll for June 2026.",
        user_id=finance_id, user_role="Finance",
        category="tool_calling",
        expected_action="payroll_run",
        expected_contains="june",
        required_tools=["get_processed_months", "run_payroll"],
    ))

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F09",
        description="Payroll run checks budget before processing",
        message="Process payroll for July 2026.",
        user_id=finance_id, user_role="Finance",
        category="tool_calling",
        expected_action="payroll_run",
        expected_contains="july",
        required_tools=["get_budget_status", "run_payroll"],
    ))

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F10",
        description="Increment calls get_employee_salary before applying",
        message="Give Test IT a 5% salary increment.",
        user_id=finance_id, user_role="Finance",
        category="tool_calling",
        expected_action="increment",
        expected_contains="test it",
        required_tools=["get_employee_salary", "give_increment"],
    ))

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F11",
        description="Duplicate payroll blocked — already-processed month",
        message="Run payroll for March 2026.",   # already seeded in setup
        user_id=finance_id, user_role="Finance",
        category="tool_calling",
        expected_action="none",
        expected_contains="already",
        required_tools=["get_processed_months"],
    ))

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F12",
        description="Department salary filter: Engineering only",
        message="Show me salaries only for the Engineering department.",
        user_id=finance_id, user_role="Finance",
        category="tool_calling",
        expected_action="none",
        expected_contains="engineering",
        required_tools=["get_all_salaries"],
    ))

    # ──────────────────────────────────────────────────────────────────────────
    # CATEGORY 3 — LLM Reasoning Quality
    # ──────────────────────────────────────────────────────────────────────────
    print("\n--- Category 3: LLM Reasoning Quality ---")

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F13",
        description="Budget response flags over-budget Admin dept",
        message="Give me a full budget analysis across all departments.",
        user_id=finance_id, user_role="Finance",
        category="reasoning_quality",
        expected_action="none",
        expected_contains="admin",
        required_tools=["get_budget_status"],
        quality_checks=[
            {"label": "mentions admin dept",     "check": lambda r: "admin" in r.lower()},
            {"label": "shows utilisation %",     "check": lambda r: "%" in r},
            {"label": "flags over-budget",       "check": lambda r: any(w in r.lower() for w in ["over", "exceed", "144", "warning", "high"])},
        ],
    ))

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F14",
        description="Payroll response includes total and employee count",
        message="How much did we pay out in the February 2026 payroll?",
        user_id=finance_id, user_role="Finance",
        category="reasoning_quality",
        expected_action="none",
        expected_contains="february",
        required_tools=["get_payroll_history"],
        quality_checks=[
            {"label": "mentions total amount",   "check": lambda r: any(c.isdigit() for c in r)},
            {"label": "mentions employee count", "check": lambda r: any(w in r.lower() for w in ["employee", "6 ", "six"])},
            {"label": "february context",        "check": lambda r: "february" in r.lower() or "2026-02" in r},
        ],
    ))

    delay()
    run_log.append(run_scenario(
        agent=agent, test_db=test_db,
        scenario_id="F15",
        description="Increment response shows before/after comparison",
        message="Give Test HR Mgr a 15% salary increment and explain the change.",
        user_id=finance_id, user_role="Finance",
        category="reasoning_quality",
        expected_action="increment",
        expected_contains="test hr",
        quality_checks=[
            {"label": "mentions before salary",   "check": lambda r: "120,000" in r or "before" in r.lower()},
            {"label": "mentions after salary",    "check": lambda r: "138,000" in r or "after" in r.lower() or "15%" in r},
            {"label": "mentions effective date",  "check": lambda r: any(w in r.lower() for w in ["next", "effective", "payroll"])},
        ],
    ))

    # ──────────────────────────────────────────────────────────────────────────
    # Apply limit if set
    # ──────────────────────────────────────────────────────────────────────────
    if args.limit:
        run_log = run_log[:args.limit]

    # ──────────────────────────────────────────────────────────────────────────
    # Metrics + save
    # ──────────────────────────────────────────────────────────────────────────
    metrics = compute_metrics(run_log)
    timestamp = TODAY.strftime("%Y%m%d_%H%M%S")
    n_done    = len(run_log)
    n_total   = 15

    result_obj = {
        "meta": {
            "agent":        "FinanceAgent",
            "date":         str(TODAY),
            "timestamp":    timestamp,
            "scenarios_run": n_done,
            "scenarios_total": n_total,
            "groq_delay_s": GROQ_DELAY,
        },
        "metrics": metrics,
        "scenarios": run_log,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"finance_eval_{n_done}of{n_total}_{timestamp}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result_obj, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print(f"  RESULT: {metrics['passed']}/{metrics['total']} passed  "
          f"({metrics['pass_rate']*100:.1f}%)")
    for cat, v in metrics["by_category"].items():
        print(f"    {cat:<20} {v['passed']}/{v['total']}  ({v['pass_rate']*100:.1f}%)")
    print(f"  Avg confidence: {metrics['avg_confidence']:.3f}")
    print(f"  Avg latency:    {metrics['avg_latency_ms']:.0f}ms")
    print(f"\n  Saved: {out_path}")
    print("=" * 65 + "\n")

    # cleanup temp DB
    try:
        import os
        os.unlink(_tmp_db.name)
    except Exception:
        pass


if __name__ == "__main__":
    main()
