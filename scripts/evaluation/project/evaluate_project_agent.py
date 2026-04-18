"""
Project Management Agent Evaluation — Deterministic, No LLM Judge

Evaluates the ProjectManagementAgent on 20 curated test questions covering:
  1. Portfolio overview questions
  2. Specific project status lookup
  3. Material shortage detection
  4. Timeline and delay analysis
  5. Team information retrieval

Scoring dimensions (each 0-3):
  1. Factual Accuracy    — does the answer contain correct project data?
  2. Completeness        — are all relevant projects/fields mentioned?
  3. Project ID Usage    — does it cite valid project IDs (PV-YYYY-NNN)?
  4. Conciseness         — is it within reasonable length (50-400 words)?

Max score: 12 per question. Pass threshold: 70% (≥ 8.4 points).

Usage:
    python scripts/evaluation/project/evaluate_project_agent.py
    python scripts/evaluation/project/evaluate_project_agent.py --limit 10

Author: Hassam Kafeel
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.agents.project_agent import ProjectManagementAgent
from src.utils.logger import get_logger

logger = get_logger(__name__)

OUT_DIR = ROOT / "evaluations" / "project"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROJECTS_DIR = ROOT / "data" / "datasets" / "projects" / "raw"


# ── ground truth test cases ───────────────────────────────────────────────────

TEST_CASES = [
    {
        "id": "PM01",
        "question": "Give me a portfolio overview — how many projects are active and what is our on-time delivery rate?",
        "expected_keywords": ["delivered", "on time", "delayed", "shop floor", "active"],
        "expected_project_ids": [],
        "category": "portfolio_overview",
        "min_words": 50,
    },
    {
        "id": "PM02",
        "question": "What is the current status of project PV-2024-001?",
        "expected_keywords": ["delivered", "ogdcl", "on time"],
        "expected_project_ids": ["PV-2024-001"],
        "category": "project_status",
        "min_words": 30,
    },
    {
        "id": "PM03",
        "question": "Which projects have material shortages reported by PPC?",
        "expected_keywords": ["shortage", "ppc", "issued", "required"],
        "expected_project_ids": [],
        "category": "material_status",
        "min_words": 30,
    },
    {
        "id": "PM04",
        "question": "What is the status of project PV-2024-002 and why was it delayed?",
        "expected_keywords": ["delayed", "engro", "stainless", "import", "port"],
        "expected_project_ids": ["PV-2024-002"],
        "category": "delay_analysis",
        "min_words": 40,
    },
    {
        "id": "PM05",
        "question": "Show me all projects currently in the shop floor phase.",
        "expected_keywords": ["shop floor", "welding", "cutting", "assembly"],
        "expected_project_ids": [],
        "category": "portfolio_filter",
        "min_words": 30,
    },
    {
        "id": "PM06",
        "question": "Who is the project manager for PV-2024-003?",
        "expected_keywords": ["tariq mahmood", "parco", "heat exchanger"],
        "expected_project_ids": ["PV-2024-003"],
        "category": "team_info",
        "min_words": 15,
    },
    {
        "id": "PM07",
        "question": "What is the timeline for PV-2024-003? Is it on track?",
        "expected_keywords": ["welding", "ndt", "may", "on track"],
        "expected_project_ids": ["PV-2024-003"],
        "category": "timeline",
        "min_words": 40,
    },
    {
        "id": "PM08",
        "question": "How many projects were delivered on time versus delayed?",
        "expected_keywords": ["on time", "delayed", "delivered"],
        "expected_project_ids": [],
        "category": "portfolio_overview",
        "min_words": 20,
    },
    {
        "id": "PM09",
        "question": "Which OGDCL projects do we have and what are their statuses?",
        "expected_keywords": ["ogdcl", "pv-2024-001", "delivered"],
        "expected_project_ids": [],
        "category": "client_filter",
        "min_words": 30,
    },
    {
        "id": "PM10",
        "question": "List all projects where PPC issued less material than required.",
        "expected_keywords": ["shortage", "issued", "required", "ppc"],
        "expected_project_ids": [],
        "category": "material_status",
        "min_words": 30,
    },
    {
        "id": "PM11",
        "question": "What is the contract value and client for PV-2024-006?",
        "expected_keywords": ["dg khan cement", "pkr", "reactor"],
        "expected_project_ids": ["PV-2024-006"],
        "category": "project_status",
        "min_words": 15,
    },
    {
        "id": "PM12",
        "question": "Which projects are in the design phase right now?",
        "expected_keywords": ["design", "in progress"],
        "expected_project_ids": [],
        "category": "portfolio_filter",
        "min_words": 20,
    },
    {
        "id": "PM13",
        "question": "What is the on-time delivery rate for XYZ Engineering?",
        "expected_keywords": ["%", "on time", "delivered"],
        "expected_project_ids": [],
        "category": "portfolio_overview",
        "min_words": 15,
    },
    {
        "id": "PM14",
        "question": "Tell me about the material status for project PV-2024-013.",
        "expected_keywords": ["shortage", "flanges", "fauji cement"],
        "expected_project_ids": ["PV-2024-013"],
        "category": "material_status",
        "min_words": 20,
    },
    {
        "id": "PM15",
        "question": "Which projects are for Engro as client?",
        "expected_keywords": ["engro"],
        "expected_project_ids": [],
        "category": "client_filter",
        "min_words": 20,
    },
    {
        "id": "PM16",
        "question": "What is the next milestone for project PV-2025-001?",
        "expected_keywords": ["milestone", "welding", "ndt"],
        "expected_project_ids": ["PV-2025-001"],
        "category": "timeline",
        "min_words": 20,
    },
    {
        "id": "PM17",
        "question": "How many projects have a contract value above PKR 30 million?",
        "expected_keywords": ["pkr", "million", "contract"],
        "expected_project_ids": [],
        "category": "portfolio_overview",
        "min_words": 15,
    },
    {
        "id": "PM18",
        "question": "Which project had the longest delay and what was the root cause?",
        "expected_keywords": ["delayed", "days", "root cause"],
        "expected_project_ids": [],
        "category": "delay_analysis",
        "min_words": 30,
    },
    {
        "id": "PM19",
        "question": "What projects are awaiting client approval?",
        "expected_keywords": ["approval", "pending", "client"],
        "expected_project_ids": [],
        "category": "portfolio_filter",
        "min_words": 15,
    },
    {
        "id": "PM20",
        "question": "Give me a summary of all projects in procurement phase including material issues.",
        "expected_keywords": ["procurement", "material", "ppc"],
        "expected_project_ids": [],
        "category": "material_status",
        "min_words": 30,
    },
]


# ── scoring functions ─────────────────────────────────────────────────────────

def score_factual_accuracy(response: str, tc: dict) -> tuple[int, str]:
    """0-3: expected keywords present in response."""
    resp_lower = response.lower()
    keywords = tc.get("expected_keywords", [])
    if not keywords:
        return 3, "PASS — no specific keywords required"
    matched = [k for k in keywords if k.lower() in resp_lower]
    ratio = len(matched) / len(keywords)
    if ratio >= 0.8:
        return 3, f"PASS — {len(matched)}/{len(keywords)} keywords found"
    elif ratio >= 0.5:
        return 2, f"PARTIAL — {len(matched)}/{len(keywords)} keywords found: missing {[k for k in keywords if k.lower() not in resp_lower]}"
    elif ratio >= 0.25:
        return 1, f"FAIL — only {len(matched)}/{len(keywords)} keywords found"
    return 0, f"FAIL — no expected keywords found (expected: {keywords[:3]})"


def score_completeness(response: str, tc: dict) -> tuple[int, str]:
    """0-3: required project IDs mentioned if specified."""
    expected_ids = tc.get("expected_project_ids", [])
    if not expected_ids:
        # No specific IDs required — check that something substantive was returned
        words = len(response.split())
        if words >= tc.get("min_words", 20):
            return 3, f"PASS — response has {words} words"
        return 1, f"PARTIAL — response only {words} words (min {tc.get('min_words', 20)})"

    found_ids = re.findall(r"PV-\d{4}-\d{3}", response.upper())
    matched = [pid for pid in expected_ids if pid in found_ids]
    if len(matched) == len(expected_ids):
        return 3, f"PASS — all required IDs found: {matched}"
    elif matched:
        return 2, f"PARTIAL — found {matched}, missing {[p for p in expected_ids if p not in matched]}"
    return 0, f"FAIL — required project IDs not mentioned: {expected_ids}"


def score_project_id_usage(response: str) -> tuple[int, str]:
    """0-3: response cites valid project IDs."""
    found_ids = re.findall(r"PV-\d{4}-\d{3}", response.upper())
    valid_ids = [
        pid for pid in found_ids
        if int(pid.split("-")[1]) in (2024, 2025)
        and 1 <= int(pid.split("-")[2]) <= 15
    ]
    invalid_ids = [pid for pid in found_ids if pid not in valid_ids]

    if invalid_ids:
        return 0, f"FAIL — hallucinated project IDs: {invalid_ids}"
    if valid_ids:
        return 3, f"PASS — cited valid IDs: {list(set(valid_ids))[:4]}"
    # No IDs mentioned — acceptable for some question types
    return 2, "ACCEPTABLE — no project IDs cited (may be appropriate for this question)"


def score_conciseness(response: str) -> tuple[int, str]:
    """0-3: response within reasonable length."""
    words = len(response.split())
    if 50 <= words <= 400:
        return 3, f"PASS — {words} words (within 50-400 target)"
    elif words < 50:
        return 1, f"FAIL — only {words} words (too brief)"
    elif words <= 600:
        return 2, f"WARN — {words} words (slightly verbose)"
    return 1, f"FAIL — {words} words (too verbose)"


# ── main evaluation loop ──────────────────────────────────────────────────────

def evaluate(limit: int = 20) -> None:
    test_cases = TEST_CASES[:limit]

    # Index projects first
    print("Indexing project documents...")
    agent = ProjectManagementAgent()
    agent.index_projects()

    results = []
    print(f"\n{'='*70}")
    print(f"Project Management Agent Evaluation — {len(test_cases)} questions")
    print(f"{'='*70}\n")

    for i, tc in enumerate(test_cases, 1):
        print(f"[{i}/{len(test_cases)}] {tc['id']} — {tc['question'][:60]}...")

        t0 = time.monotonic()
        try:
            result = agent.run(tc["question"])
            latency = time.monotonic() - t0
            response = result.response
        except Exception as exc:
            print(f"  ERROR: {exc}")
            results.append({
                "id": tc["id"],
                "question": tc["question"],
                "category": tc["category"],
                "error": str(exc),
                "total_score": 0,
                "max_score": 12,
            })
            continue

        s_fact,  r_fact  = score_factual_accuracy(response, tc)
        s_comp,  r_comp  = score_completeness(response, tc)
        s_ids,   r_ids   = score_project_id_usage(response)
        s_conc,  r_conc  = score_conciseness(response)

        total = s_fact + s_comp + s_ids + s_conc
        pct   = round(total / 12 * 100, 1)

        print(f"  Response: \"{response[:100]}{'...' if len(response) > 100 else ''}\"")
        print(f"  Factual accuracy:  {s_fact}/3 — {r_fact}")
        print(f"  Completeness:      {s_comp}/3 — {r_comp}")
        print(f"  Project ID usage:  {s_ids}/3  — {r_ids}")
        print(f"  Conciseness:       {s_conc}/3 — {r_conc}")
        print(f"  TOTAL: {total}/12 ({pct}%) | latency={latency:.1f}s | conf={result.confidence:.0%}\n")

        results.append({
            "id":                tc["id"],
            "question":          tc["question"],
            "category":          tc["category"],
            "response":          response,
            "word_count":        len(response.split()),
            "factual_accuracy":  s_fact,
            "completeness":      s_comp,
            "project_id_usage":  s_ids,
            "conciseness":       s_conc,
            "total_score":       total,
            "max_score":         12,
            "pct":               pct,
            "latency_s":         round(latency, 2),
            "confidence":        result.confidence,
            "tools_called":      result.tools_called,
            "project_ids_cited": result.project_ids,
            "reasons": {
                "factual_accuracy":  r_fact,
                "completeness":      r_comp,
                "project_id_usage":  r_ids,
                "conciseness":       r_conc,
            },
        })

    # ── aggregate ─────────────────────────────────────────────────────────────
    print(f"{'='*70}")
    print("AGGREGATE RESULTS")
    print(f"{'='*70}")

    scored = [r for r in results if "error" not in r]
    if not scored:
        print("No successful evaluations.")
        return

    def _mean(vals): return round(sum(vals) / len(vals), 2) if vals else 0.0

    avg_total = _mean([r["total_score"] for r in scored])
    avg_pct   = _mean([r["pct"] for r in scored])
    avg_fact  = _mean([r["factual_accuracy"] for r in scored])
    avg_comp  = _mean([r["completeness"] for r in scored])
    avg_ids   = _mean([r["project_id_usage"] for r in scored])
    avg_conc  = _mean([r["conciseness"] for r in scored])
    avg_lat   = _mean([r["latency_s"] for r in scored])
    avg_conf  = _mean([r["confidence"] for r in scored])
    pass_rate = round(sum(1 for r in scored if r["pct"] >= 70) / len(scored) * 100, 1)

    # Per-category breakdown
    categories = {}
    for r in scored:
        cat = r["category"]
        categories.setdefault(cat, []).append(r["total_score"])

    print(f"  Questions evaluated:   {len(scored)}")
    print(f"  Avg total score:       {avg_total}/12  ({avg_pct}%)")
    print(f"  Pass rate (>=70%):     {pass_rate}%")
    print(f"  Avg factual accuracy:  {avg_fact}/3")
    print(f"  Avg completeness:      {avg_comp}/3")
    print(f"  Avg project ID usage:  {avg_ids}/3")
    print(f"  Avg conciseness:       {avg_conc}/3")
    print(f"  Avg latency:           {avg_lat:.1f}s")
    print(f"  Avg confidence:        {avg_conf:.0%}")
    print(f"\n  Per-category averages:")
    for cat, scores in sorted(categories.items()):
        print(f"    {cat:<25} {_mean(scores):.1f}/12")

    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = OUT_DIR / f"project_eval_{len(scored)}q_{ts}.json"
    summary = {
        "timestamp":           ts,
        "n_evaluated":         len(scored),
        "n_errors":            len(results) - len(scored),
        "avg_total_score":     avg_total,
        "avg_pct":             avg_pct,
        "pass_rate_pct":       pass_rate,
        "avg_factual_accuracy": avg_fact,
        "avg_completeness":    avg_comp,
        "avg_project_id_usage": avg_ids,
        "avg_conciseness":     avg_conc,
        "avg_latency_s":       avg_lat,
        "avg_confidence":      avg_conf,
        "categories":          {k: _mean(v) for k, v in categories.items()},
        "questions":           results,
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Project Management Agent")
    parser.add_argument("--limit", type=int, default=20,
                        help="Number of test questions (default: 20)")
    args = parser.parse_args()
    evaluate(limit=args.limit)
