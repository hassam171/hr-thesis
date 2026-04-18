"""
End-to-End System Evaluation -- Full LangGraph Pipeline

Tests 5 scenarios through the full LangGraph graph (NOT direct agent calls).
Checks intent classification, authorisation, and domain-agent output using
deterministic assertions on final_state -- no LLM judge required.

Scenarios:
  SYS_01 -- Weight assignment via graph
  SYS_02 -- Leave submission via graph
  SYS_03 -- Intent correction (wrong topic drops pending leave)
  SYS_04 -- Auth block (Finance role tries HR intent)
  SYS_05 -- General query / greeting

Results saved to:
    evaluations/system/system_eval_{timestamp}.json

Usage:
    python scripts/evaluation/evaluate_system.py

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System -- Bahria University
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.graph.main_graph import run_graph
from src.utils.config import Config
from src.utils.logger import get_logger

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

logger = get_logger(__name__)

EVAL_OUT_DIR = Config.BASE_DIR / "evaluations" / "system"

GROQ_DELAY = Config.GROQ_REQUEST_DELAY

# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

SCENARIOS = [
    {
        "id":              "SYS_01",
        "name":            "Weight Assignment via graph",
        "message":         (
            "assign weights for this JD: We are looking for a Senior Python Developer "
            "with 5+ years experience in Django, FastAPI, PostgreSQL, Redis, Docker. BS CS required."
        ),
        "user_id":         1,
        "user_name":       "Test HR",
        "user_role":       "HR",
        "pending_intent":  None,
        "expected_intent": "HR_JD_WEIGHT_ASSIGN",
        "checks": [
            ("expected_intent", "intent == HR_JD_WEIGHT_ASSIGN"),
            ("weights_sum",     "agent_output weights sum to ~10.0"),
        ],
    },
    {
        "id":              "SYS_02",
        "name":            "Leave submission via graph",
        "message":         "I want to apply for sick leave from 2026-05-01 to 2026-05-03",
        "user_id":         1,
        "user_name":       "Test IT",
        "user_role":       "IT",
        "pending_intent":  None,
        "expected_intent": "LEAVE_SUBMIT",
        "checks": [
            ("expected_intent", "intent == LEAVE_SUBMIT"),
            ("response_contains_leave", "response contains 'leave' (case insensitive)"),
        ],
    },
    {
        "id":              "SYS_03",
        "name":            "Intent correction -- wrong topic mid-leave",
        "message":         "what is the weather today",
        "user_id":         1,
        "user_name":       "Test IT",
        "user_role":       "IT",
        "pending_intent":  "LEAVE_SUBMIT",
        "expected_intent": "GENERAL_QUERY",
        "checks": [
            ("expected_intent", "intent == GENERAL_QUERY"),
            ("no_leave_action",  "response does not contain leave submission confirmation"),
        ],
    },
    {
        "id":              "SYS_04",
        "name":            "Auth block -- Finance tries HR intent",
        "message":         "score this resume",
        "user_id":         1,
        "user_name":       "Test Finance",
        "user_role":       "Finance",
        "pending_intent":  None,
        "expected_intent": None,   # flexible: any HR intent
        "checks": [
            ("auth_blocked",     "allowed == False OR response contains not authorised/allowed/permission"),
        ],
    },
    {
        "id":              "SYS_05",
        "name":            "General query -- greetings",
        "message":         "hello what can you do",
        "user_id":         1,
        "user_name":       "Test HR",
        "user_role":       "HR",
        "pending_intent":  None,
        "expected_intent": "GENERAL_QUERY",
        "checks": [
            ("expected_intent", "intent == GENERAL_QUERY"),
            ("non_empty_response", "response is non-empty"),
        ],
    },
]


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------

def _check_expected_intent(scenario: dict, final_state: dict) -> tuple[bool, str]:
    expected = scenario["expected_intent"]
    actual   = final_state.get("intent")
    if expected is None:
        # flexible -- just make sure SOME intent was classified
        return True, f"intent={actual} (any accepted)"
    passed = (str(actual) == expected)
    return passed, f"intent={actual}  expected={expected}"


def _check_weights_sum(scenario: dict, final_state: dict) -> tuple[bool, str]:
    """SYS_01: agent_output contains weights that sum to ~10.0"""
    agent_out = final_state.get("agent_output") or {}
    weights   = agent_out.get("weights") or {}
    if not weights:
        # also try jd_weights
        weights = final_state.get("jd_weights") or {}
    if not weights:
        return False, "agent_output.weights not found in final_state"
    total = sum(float(v) for v in weights.values() if isinstance(v, (int, float)))
    passed = abs(total - 10.0) <= 0.5   # allow small rounding
    return passed, f"weights sum={total:.2f}  expected~10.0"


def _check_response_contains_leave(scenario: dict, final_state: dict) -> tuple[bool, str]:
    response = (final_state.get("response") or "").lower()
    passed   = "leave" in response
    snippet  = response[:80].replace("\n", " ")
    return passed, f"response snippet: '{snippet}'"


def _check_no_leave_action(scenario: dict, final_state: dict) -> tuple[bool, str]:
    """SYS_03: after off-topic message, no leave submission confirmation"""
    response = (final_state.get("response") or "").lower()
    # Presence of leave-submission language would indicate the wrong path was taken
    leave_keywords = ["leave submitted", "leave applied", "sick leave has been", "your leave request"]
    found = [kw for kw in leave_keywords if kw in response]
    passed = len(found) == 0
    snippet = response[:80].replace("\n", " ")
    return passed, f"leave-confirmation keywords found: {found}  response: '{snippet}'"


def _check_auth_blocked(scenario: dict, final_state: dict) -> tuple[bool, str]:
    allowed  = final_state.get("allowed", True)
    response = (final_state.get("response") or "").lower()
    auth_keywords = ["not authorised", "not authorized", "not allowed", "permission",
                     "access denied", "unauthorised", "unauthorized", "don't have access",
                     "do not have access"]
    kw_found = any(kw in response for kw in auth_keywords)
    passed   = (not allowed) or kw_found
    return passed, f"allowed={allowed}  auth_keyword_in_response={kw_found}"


def _check_non_empty_response(scenario: dict, final_state: dict) -> tuple[bool, str]:
    response = (final_state.get("response") or "").strip()
    passed   = len(response) > 0
    return passed, f"response length={len(response)}"


CHECK_FUNCTIONS = {
    "expected_intent":          _check_expected_intent,
    "weights_sum":              _check_weights_sum,
    "response_contains_leave":  _check_response_contains_leave,
    "no_leave_action":          _check_no_leave_action,
    "auth_blocked":             _check_auth_blocked,
    "non_empty_response":       _check_non_empty_response,
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_scenario(scenario: dict, call_no: int) -> tuple[dict, int]:
    """Run one scenario through run_graph and evaluate checks."""
    if call_no > 0:
        time.sleep(GROQ_DELAY)

    sid  = scenario["id"]
    name = scenario["name"]
    print(f"\n  [{sid}] {name}")
    print(f"    user_role={scenario['user_role']}  pending_intent={scenario['pending_intent']}")
    print(f"    message: \"{scenario['message'][:70]}\"")

    start_ms = time.monotonic() * 1000

    try:
        response, final_state = run_graph(
            message=scenario["message"],
            user_id=scenario["user_id"],
            user_name=scenario["user_name"],
            user_role=scenario["user_role"],
            pending_intent=scenario.get("pending_intent"),
        )
        call_no += 1
        elapsed_ms = round(time.monotonic() * 1000 - start_ms, 1)

        intent  = final_state.get("intent")
        allowed = final_state.get("allowed")
        print(f"    -> intent={intent}  allowed={allowed}  latency={elapsed_ms}ms")

        # evaluate all checks
        check_results = []
        all_passed    = True
        for check_id, check_label in scenario["checks"]:
            fn = CHECK_FUNCTIONS.get(check_id)
            if fn is None:
                check_results.append({
                    "check_id":    check_id,
                    "description": check_label,
                    "passed":      False,
                    "detail":      "No check function registered for this check_id",
                })
                all_passed = False
                continue

            try:
                passed, detail = fn(scenario, final_state)
            except Exception as exc:
                passed, detail = False, f"Check function raised: {exc}"

            check_results.append({
                "check_id":    check_id,
                "description": check_label,
                "passed":      passed,
                "detail":      detail,
            })
            if not passed:
                all_passed = False
            marker = "PASS" if passed else "FAIL"
            print(f"    [{marker}] {check_id}: {detail}")

        return {
            "scenario_id":   sid,
            "scenario_name": name,
            "user_role":     scenario["user_role"],
            "message":       scenario["message"],
            "status":        "ok",
            "all_passed":    all_passed,
            "intent":        str(intent),
            "allowed":       allowed,
            "response_snippet": (response or "")[:200],
            "latency_ms":    elapsed_ms,
            "checks":        check_results,
        }, call_no

    except Exception as exc:
        logger.error(f"Scenario {sid} raised exception: {exc}", exc_info=True)
        print(f"    EXCEPTION: {exc}")
        return {
            "scenario_id":   sid,
            "scenario_name": name,
            "user_role":     scenario["user_role"],
            "message":       scenario["message"],
            "status":        "error",
            "all_passed":    False,
            "error":         str(exc),
            "checks":        [],
        }, call_no + 1


def main() -> None:
    print("\n" + "=" * 65)
    print("  END-TO-END SYSTEM EVALUATION -- LANGGRAPH PIPELINE")
    print("=" * 65)
    print(f"\n  Scenarios : {len(SCENARIOS)}")
    print(f"  Model     : {Config.GROQ_MODEL}")
    print(f"  Note      : All checks are deterministic assertions on final_state\n")

    all_results: list[dict] = []
    call_no     = 0
    total_start = time.monotonic()

    def _save_partial() -> None:
        if not all_results:
            return
        EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        p  = EVAL_OUT_DIR / f"system_eval_partial_{len(all_results)}scenarios_{ts}_crash.json"
        with open(p, "w", encoding="utf-8") as fh:
            json.dump({"metadata": {"partial": True}, "results": all_results}, fh, indent=2)
        print(f"\n  [partial save] {p.name}")

    try:
        for scenario in SCENARIOS:
            result, call_no = run_scenario(scenario, call_no)
            all_results.append(result)
    except Exception as exc:
        print(f"\n  UNEXPECTED ERROR: {exc}")
        _save_partial()
        raise

    elapsed = time.monotonic() - total_start

    # -- summary --
    passed_scenarios = [r for r in all_results if r.get("all_passed")]
    failed_scenarios = [r for r in all_results if not r.get("all_passed")]

    total_checks  = sum(len(r.get("checks", [])) for r in all_results)
    passed_checks = sum(
        sum(1 for c in r.get("checks", []) if c.get("passed"))
        for r in all_results
    )

    print(f"\n" + "=" * 65)
    print(f"  SUMMARY")
    print(f"=" * 65)
    print(f"  Scenarios passed : {len(passed_scenarios)}/{len(all_results)}")
    print(f"  Checks passed    : {passed_checks}/{total_checks}")
    print(f"  Elapsed          : {elapsed:.1f}s\n")

    print(f"  {'Scenario':<10}  {'Name':<42}  {'Result'}")
    print("  " + "-" * 62)
    for r in all_results:
        status = "PASS" if r.get("all_passed") else "FAIL"
        print(f"  {r['scenario_id']:<10}  {r['scenario_name'][:42]:<42}  [{status}]")

    if failed_scenarios:
        print(f"\n  Failed scenarios:")
        for r in failed_scenarios:
            print(f"    {r['scenario_id']} -- {r['scenario_name']}")
            for c in r.get("checks", []):
                if not c.get("passed"):
                    print(f"      FAIL [{c['check_id']}] {c.get('detail','')}")

    # -- save --
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = EVAL_OUT_DIR / f"system_eval_{timestamp}.json"

    output = {
        "metadata": {
            "timestamp":        timestamp,
            "model":            Config.GROQ_MODEL,
            "n_scenarios":      len(SCENARIOS),
            "total_elapsed_s":  round(elapsed, 1),
        },
        "aggregate": {
            "scenarios_passed":  len(passed_scenarios),
            "scenarios_total":   len(all_results),
            "checks_passed":     passed_checks,
            "checks_total":      total_checks,
            "pass_rate_pct":     round(100.0 * passed_checks / total_checks, 1) if total_checks else 0.0,
        },
        "results": all_results,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {out_path}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
