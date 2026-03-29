"""
Intent Agent — Behaviour Tests

Tests classification, slot extraction, missing slot detection,
and multi-turn slot filling across all modules.

Usage:
    python scripts/test_intent_agent.py
    python scripts/test_intent_agent.py --fast   # skip slow LLM cases

Author: Hassam Kafeel
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.agents.intent_agent import IntentAgent

agent = IntentAgent()

PASS = "PASS"
FAIL = "FAIL"

results = []


def test(label: str, message: str, role: str,
         expect_intent: str,
         expect_slots: dict | None = None,
         expect_missing: list | None = None,
         expect_follow_up: bool | None = None):

    start = time.monotonic()
    result = agent.classify(message, role)
    elapsed = time.monotonic() - start

    ok_intent  = result.intent == expect_intent
    ok_slots   = all(result.slots.get(k) == v
                     for k, v in (expect_slots or {}).items())
    ok_missing = (set(result.missing_slots) == set(expect_missing)
                  if expect_missing is not None else True)
    ok_fu      = ((result.follow_up is not None) == expect_follow_up
                  if expect_follow_up is not None else True)

    status = PASS if (ok_intent and ok_slots and ok_missing and ok_fu) else FAIL
    results.append(status)

    icon = "OK" if status == PASS else "!!"
    print(f"[{icon}] {label}")
    print(f"     message   : {message!r}  (role={role})")
    print(f"     intent    : {result.intent}  "
          f"{'OK' if ok_intent else f'EXPECTED {expect_intent}'}")
    print(f"     confidence: {result.confidence:.2f}")
    print(f"     slots     : {result.slots}")
    if expect_missing is not None:
        print(f"     missing   : {result.missing_slots}  "
              f"{'OK' if ok_missing else f'EXPECTED {expect_missing}'}")
    if result.follow_up:
        print(f"     follow_up : {result.follow_up}")
    print(f"     latency   : {elapsed:.1f}s")
    print()


# ══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("  INTENT AGENT BEHAVIOUR TESTS")
print("=" * 65 + "\n")

# ── LEAVE_SUBMIT: only from_date given ────────────────────────────────────────
print("--- LEAVE SUBMIT (partial input) ---\n")

test(
    label="Only from_date — should ask for to_date",
    message="apply leave for 01-04-2026",
    role="IT",
    expect_intent="LEAVE_SUBMIT",
    expect_slots={"from_date": "2026-04-01"},
    expect_missing=["to_date", "leave_type"],
    expect_follow_up=True,
)

test(
    label="from+to date, no leave type — should ask type",
    message="I need leave from 5 April to 8 April",
    role="Other",
    expect_intent="LEAVE_SUBMIT",
    expect_slots={"from_date": "2026-04-05", "to_date": "2026-04-08"},
    expect_missing=["leave_type"],
    expect_follow_up=True,
)

test(
    label="Full leave request — no missing slots",
    message="I need sick leave from 10 April to 12 April, doctor appointment",
    role="Finance",
    expect_intent="LEAVE_SUBMIT",
    expect_slots={
        "from_date":  "2026-04-10",
        "to_date":    "2026-04-12",
        "leave_type": "Sick",
    },
    expect_missing=[],
    expect_follow_up=False,
)

test(
    label="Emergency leave, single day",
    message="emergency leave tomorrow 2026-04-04",
    role="HR",
    expect_intent="LEAVE_SUBMIT",
    expect_missing=["to_date"],   # single day — to_date not implied
    expect_follow_up=True,
)

# ── LEAVE VIEW ─────────────────────────────────────────────────────────────────
print("--- LEAVE VIEW ---\n")

test(
    label="View own leaves",
    message="show my leave history",
    role="IT",
    expect_intent="LEAVE_VIEW_OWN",
    expect_missing=[],
)

test(
    label="Check leave status",
    message="did my leave get approved?",
    role="Other",
    expect_intent="LEAVE_VIEW_OWN",
)

test(
    label="HR views all pending",
    message="show me all pending leave requests",
    role="HR",
    expect_intent="LEAVE_VIEW_ALL",
    expect_missing=[],
)

test(
    label="HR views specific employee",
    message="show me Ali Ahmed's leave history",
    role="HR",
    expect_intent="LEAVE_VIEW_EMPLOYEE",
    expect_missing=[],
)

# ── HR PIPELINE ────────────────────────────────────────────────────────────────
print("--- HR PIPELINE ---\n")

test(
    label="HR: assign JD weights (text input implied)",
    message="assign weights to this job description",
    role="HR",
    expect_intent="HR_JD_WEIGHT_ASSIGN",
)

test(
    label="HR: score resumes with JD",
    message="I have 5 CVs and a job description, score them",
    role="HR",
    expect_intent="HR_SCORE_WITH_JD",
)

test(
    label="IT user tries resume scoring — should be UNKNOWN",
    message="score these resumes against the job description",
    role="IT",
    expect_intent="UNKNOWN",
)

test(
    label="Finance user tries HR pipeline — should be UNKNOWN",
    message="run the resume pipeline for me",
    role="Finance",
    expect_intent="UNKNOWN",
)

# ── GENERAL ────────────────────────────────────────────────────────────────────
print("--- GENERAL ---\n")

test(
    label="Greeting",
    message="hello",
    role="Other",
    expect_intent="GENERAL_QUERY",
    expect_missing=[],
)

test(
    label="Help request",
    message="what can you do?",
    role="Finance",
    expect_intent="GENERAL_QUERY",
)

test(
    label="Completely off-topic",
    message="who won the cricket match yesterday?",
    role="IT",
    expect_intent="UNKNOWN",
)

# ══════════════════════════════════════════════════════════════════════════════
passed = results.count(PASS)
failed = results.count(FAIL)
total  = len(results)

print("=" * 65)
print(f"  RESULTS: {passed}/{total} passed  |  {failed} failed")
print("=" * 65)
