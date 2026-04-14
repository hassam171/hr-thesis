"""
Master Evaluation Runner — All Agents

Orchestrates the full evaluation pipeline across all agents.
Run agents ONE AT A TIME to stay within the Groq 100k TPD limit.

Agents:
  --agent weight   Weight Assignment Agent  (Groq llama-3.3-70b)
  --agent leave    Leave Management Agent   (Groq llama-3.3-70b)
  --agent finance  Finance Agent            (Groq llama-3.3-70b)
  --agent resume   Resume Extractor Agent   (Groq llama-3.3-70b, no-run by default)
  --agent scoring  Resume Scoring Agent     (Groq llama-3.3-70b)
  --agent all      All agents in sequence (WARNING: uses ~600k+ tokens — 6+ day budget)

Weight-agent pipeline (steps 1-6):
  1. Delete old weight-agent artefacts
  2. Few-shot evaluation  (20 JDs, tool-calling + RAG)
  3. Zero-shot ablation   (20 JDs, no retrieval)
  4. Consistency test     (20 JDs × 3 runs)
  5. Unseen JD validation (3 LinkedIn JDs)
  6. Generate thesis figures (Fig 1-13)
  7. Generate evaluation report PDF

Leave-agent pipeline (steps 1-3):
  1. Run 22-scenario evaluation
  2. Generate thesis figures (fig1–3)
  3. Generate evaluation report PDF

Finance-agent pipeline (steps 1-3):
  1. Run 15-scenario evaluation
  2. Generate thesis figures (fig1–3)
  3. Generate evaluation report PDF

Resume Extractor pipeline (steps 1-3):
  1. Score extracted JSONs against annotated ground truth
  2. Generate thesis figures (fig1–5)
  3. Generate evaluation report PDF
  NOTE: Step 1 uses --no-run by default (score only, no LLM calls).
        To actually run extraction, pass --resume-run.

Scoring agent pipeline (steps 1-4):
  0. Seed ChromaDB scoring_examples with 15 stratified few-shot pairs
  1. Few-shot evaluation (~51 held-out pairs, retrieve_scoring_examples ON)
  2. Zero-shot ablation  (~51 pairs, retrieve_scoring_examples disabled)
  3. Generate thesis figures (fig1–7)
  4. Generate evaluation report PDF
  NOTE: Seed pairs (15) are excluded from eval — train/test split.
        Use --scoring-limit N for quick test.
        Use --scoring-domain finance/hr/python for domain-only evaluation.

Token estimates (Groq 100k TPD):
  Weight  : ~120k tokens (2-day budget, needs local Ollama or two sessions)
  Leave   : ~80k  tokens (within 1-day budget)
  Finance : ~70k  tokens (within 1-day budget)
  Resume  : ~0k   tokens (scoring only, no LLM calls by default)
  Scoring : ~200k tokens (2–3 day budget — 66 pairs × ~3k tokens each)

Usage:
    python scripts/evaluation/run_all_evaluations.py --agent leave
    python scripts/evaluation/run_all_evaluations.py --agent finance
    python scripts/evaluation/run_all_evaluations.py --agent resume
    python scripts/evaluation/run_all_evaluations.py --agent resume --resume-run
    python scripts/evaluation/run_all_evaluations.py --agent scoring
    python scripts/evaluation/run_all_evaluations.py --agent scoring --scoring-limit 6
    python scripts/evaluation/run_all_evaluations.py --agent scoring --scoring-domain finance
    python scripts/evaluation/run_all_evaluations.py --agent weight --skip-consistency
    python scripts/evaluation/run_all_evaluations.py --agent all --dry-run

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

BASE_DIR          = Path(__file__).resolve().parents[2]
WEIGHT_EVAL_DIR   = BASE_DIR / "evaluations" / "weight_assignment"
LEAVE_EVAL_DIR    = BASE_DIR / "evaluations" / "leave_management"
FINANCE_EVAL_DIR  = BASE_DIR / "evaluations" / "finance"
RESUME_EVAL_DIR   = BASE_DIR / "evaluations" / "resume_extraction"
SCORING_EVAL_DIR  = BASE_DIR / "evaluations" / "scoring"
PYTHON            = sys.executable

SCRIPTS = BASE_DIR / "scripts" / "evaluation"


def banner(msg: str, char: str = "=") -> None:
    width = 65
    print(f"\n{char * width}")
    print(f"  {msg}")
    print(f"{char * width}")


def run_step(label: str, cmd: list[str], dry_run: bool = False) -> bool:
    """Run a subprocess step, return True on success."""
    print(f"\n  >> {label}")
    print(f"     {' '.join(str(c) for c in cmd)}")
    if dry_run:
        print("     [DRY RUN — skipped]")
        return True

    start = time.monotonic()
    result = subprocess.run(cmd, cwd=str(BASE_DIR))
    elapsed = time.monotonic() - start

    if result.returncode == 0:
        print(f"     Done in {elapsed:.0f}s")
        return True
    else:
        print(f"     FAILED (exit code {result.returncode}) after {elapsed:.0f}s")
        return False


def delete_weight_artefacts(dry_run: bool = False) -> None:
    banner("STEP 0 — Cleaning up old weight-agent artefacts", "-")
    patterns = ["weight_eval_*.json", "results_*.json", "consistency_*.json"]
    for pat in patterns:
        for f in WEIGHT_EVAL_DIR.glob(pat):
            print(f"  DELETE: {f.name}")
            if not dry_run:
                f.unlink()

    unseen_dir = WEIGHT_EVAL_DIR / "unseen_jd_samples"
    for f in unseen_dir.glob("unseen_eval_*.json"):
        print(f"  DELETE: unseen_jd_samples/{f.name}")
        if not dry_run:
            f.unlink()

    fig_dir = WEIGHT_EVAL_DIR / "thesis_figures"
    if fig_dir.exists():
        for ext in ("*.png", "*.pdf"):
            for f in fig_dir.glob(ext):
                print(f"  DELETE: thesis_figures/{f.name}")
                if not dry_run:
                    f.unlink()

    if dry_run:
        print("  [DRY RUN — nothing deleted]")
    else:
        print("  Cleanup complete.")


# ── Weight Agent Pipeline ─────────────────────────────────────────────────────

def run_weight_pipeline(args) -> tuple[int, int]:
    banner("WEIGHT ASSIGNMENT AGENT — EVALUATION PIPELINE")
    print("  Token estimate : ~120k (use local Ollama — exceeds Groq 100k TPD)")
    print("  Scenarios      : 20 JDs few-shot + 20 zero-shot + consistency + unseen")

    steps_ok = steps_fail = 0
    dry_run = args.dry_run

    delete_weight_artefacts(dry_run)

    banner("STEP 1 — Few-Shot Evaluation (20 JDs, tool-calling + RAG)", "-")
    ok = run_step("Few-shot eval",
                  [PYTHON, SCRIPTS / "weight_assignment" / "evaluate_weight_agent.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    banner("STEP 2 — Zero-Shot Ablation (20 JDs, no retrieval)", "-")
    ok = run_step("Zero-shot eval",
                  [PYTHON, SCRIPTS / "weight_assignment" / "evaluate_weight_agent.py",
                   "--zero-shot"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    if not args.skip_consistency:
        banner(f"STEP 3 — Consistency (20 JDs x {args.consistency_runs} runs)", "-")
        ok = run_step("Consistency eval",
                      [PYTHON, SCRIPTS / "weight_assignment" / "evaluate_consistency.py",
                       "--runs", str(args.consistency_runs), "--jds", "20"],
                      dry_run)
        steps_ok += ok; steps_fail += not ok
    else:
        print("\n  STEP 3 — Consistency: SKIPPED")

    if not args.skip_unseen:
        banner("STEP 4 — Unseen LinkedIn JD Validation (3 JDs)", "-")
        ok = run_step("Unseen JD eval",
                      [PYTHON, SCRIPTS / "weight_assignment" / "evaluate_unseen_jds.py"],
                      dry_run)
        steps_ok += ok; steps_fail += not ok
    else:
        print("\n  STEP 4 — Unseen JDs: SKIPPED")

    banner("STEP 5 — Generate Thesis Figures (Fig 1-13)", "-")
    ok = run_step("Visualize results",
                  [PYTHON, SCRIPTS / "weight_assignment" / "visualize_results.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    banner("STEP 6 — Generate Evaluation Report PDF", "-")
    ok = run_step("Generate report",
                  [PYTHON, SCRIPTS / "weight_assignment" / "generate_report.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    return steps_ok, steps_fail


# ── Leave Agent Pipeline ──────────────────────────────────────────────────────

def run_leave_pipeline(args) -> tuple[int, int]:
    banner("LEAVE MANAGEMENT AGENT — EVALUATION PIPELINE")
    print("  Token estimate : ~80k (within Groq 100k TPD daily budget)")
    print("  Scenarios      : 22 (10 policy + 8 tool-calling + 4 reasoning)")

    steps_ok = steps_fail = 0
    dry_run = args.dry_run

    banner("STEP 1 — Run 22-Scenario Evaluation", "-")
    ok = run_step("Leave eval",
                  [PYTHON, SCRIPTS / "leave_management" / "evaluate_leave_agent.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    banner("STEP 2 — Generate Thesis Figures", "-")
    ok = run_step("Visualize results",
                  [PYTHON, SCRIPTS / "leave_management" / "visualize_results.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    banner("STEP 3 — Generate Evaluation Report PDF", "-")
    ok = run_step("Generate report",
                  [PYTHON, SCRIPTS / "leave_management" / "generate_report.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    return steps_ok, steps_fail


# ── Finance Agent Pipeline ────────────────────────────────────────────────────

def run_finance_pipeline(args) -> tuple[int, int]:
    banner("FINANCE AGENT — EVALUATION PIPELINE")
    print("  Token estimate : ~70k (within Groq 100k TPD daily budget)")
    print("  Scenarios      : 15 (6 DB actions + 6 tool-calling + 3 reasoning)")

    steps_ok = steps_fail = 0
    dry_run = args.dry_run

    banner("STEP 1 — Run 15-Scenario Evaluation", "-")
    ok = run_step("Finance eval",
                  [PYTHON, SCRIPTS / "finance" / "evaluate_finance_agent.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    banner("STEP 2 — Generate Thesis Figures", "-")
    ok = run_step("Visualize results",
                  [PYTHON, SCRIPTS / "finance" / "visualize_results.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    banner("STEP 3 — Generate Evaluation Report PDF", "-")
    ok = run_step("Generate report",
                  [PYTHON, SCRIPTS / "finance" / "generate_report.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    return steps_ok, steps_fail


# ── Resume Extractor Pipeline ─────────────────────────────────────────────────

def run_resume_pipeline(args) -> tuple[int, int]:
    banner("RESUME EXTRACTOR AGENT — EVALUATION PIPELINE")
    print("  Token estimate : ~0k  (scoring only, no LLM calls unless --resume-run)")
    print("  Resumes        : up to 60 (annotated ground truth required)")

    steps_ok = steps_fail = 0
    dry_run = args.dry_run

    banner("STEP 1 — Score Extracted JSONs Against Ground Truth", "-")
    eval_cmd = [
        PYTHON,
        SCRIPTS / "resume_extraction" / "evaluate_resume_extractor.py",
    ]
    if not args.resume_run:
        eval_cmd.append("--no-run")   # default: score existing JSONs only
    if args.resume_limit:
        eval_cmd += ["--limit", str(args.resume_limit)]

    ok = run_step("Resume extraction eval", eval_cmd, dry_run)
    steps_ok += ok; steps_fail += not ok

    banner("STEP 2 — Generate Thesis Figures", "-")
    ok = run_step("Visualize results",
                  [PYTHON, SCRIPTS / "resume_extraction" / "visualize_results.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    banner("STEP 3 — Generate Evaluation Report PDF", "-")
    ok = run_step("Generate report",
                  [PYTHON, SCRIPTS / "resume_extraction" / "generate_report.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    return steps_ok, steps_fail


# ── Scoring Agent Pipeline ────────────────────────────────────────────────────

def run_scoring_pipeline(args) -> tuple[int, int]:
    banner("RESUME SCORING AGENT — EVALUATION PIPELINE")
    print("  Token estimate : ~100k few-shot + ~100k zero-shot (2-3 day budget)")
    print("  Eval pairs     : ~51 held-out  |  15 used as ChromaDB seeds")
    print("  Train/test     : scoring_few_shot.jsonl (seed) / scoring_gt.jsonl (eval)")

    steps_ok = steps_fail = 0
    dry_run  = args.dry_run

    base_eval_cmd = [PYTHON, SCRIPTS / "scoring" / "evaluate_scoring_agent.py"]
    if getattr(args, "scoring_limit", None):
        base_eval_cmd += ["--limit", str(args.scoring_limit)]
    if getattr(args, "scoring_domain", None):
        base_eval_cmd += ["--domain", args.scoring_domain]

    banner("STEP 0 — Seed ChromaDB scoring_examples (15 few-shot pairs)", "-")
    ok = run_step("Seed scoring examples",
                  [PYTHON, BASE_DIR / "scripts" / "tools" / "seed_scoring_examples.py", "--clear"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    banner("STEP 1 — Few-Shot Evaluation (~51 held-out pairs, RAG calibration ON)", "-")
    ok = run_step("Few-shot scoring eval", base_eval_cmd, dry_run)
    steps_ok += ok; steps_fail += not ok

    banner("STEP 2 — Zero-Shot Ablation (~51 pairs, no few-shot calibration)", "-")
    ok = run_step("Zero-shot scoring eval", base_eval_cmd + ["--zero-shot"], dry_run)
    steps_ok += ok; steps_fail += not ok

    banner("STEP 3 — Generate Thesis Figures (Fig 1-7)", "-")
    ok = run_step("Visualize results",
                  [PYTHON, SCRIPTS / "scoring" / "visualize_results.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    banner("STEP 4 — Generate Evaluation Report PDF", "-")
    ok = run_step("Generate report",
                  [PYTHON, SCRIPTS / "scoring" / "generate_report.py"],
                  dry_run)
    steps_ok += ok; steps_fail += not ok

    return steps_ok, steps_fail


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run evaluation pipeline for one or all agents"
    )
    parser.add_argument(
        "--agent",
        choices=["weight", "leave", "finance", "resume", "scoring", "all"],
        default="leave",
        help="Which agent to evaluate (default: leave)",
    )
    # Weight-specific flags
    parser.add_argument("--skip-consistency", action="store_true",
                        help="[weight] Skip consistency test (saves ~20 min)")
    parser.add_argument("--skip-unseen",      action="store_true",
                        help="[weight] Skip unseen JD evaluation")
    parser.add_argument("--consistency-runs", type=int, default=3,
                        help="[weight] Runs per JD in consistency test (default: 3)")
    # Resume-specific flags
    parser.add_argument("--resume-run",   action="store_true",
                        help="[resume] Actually run extraction (default: score-only mode)")
    parser.add_argument("--resume-limit", type=int, default=None,
                        help="[resume] Limit number of resumes to evaluate")
    # Scoring-specific flags
    parser.add_argument("--scoring-limit", type=int, default=None,
                        help="[scoring] Evaluate only first N pairs (default: all 66)")
    parser.add_argument("--scoring-domain", type=str, default=None,
                        choices=["finance", "hr", "it"],
                        help="[scoring] Evaluate only this domain subset")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show plan without executing anything")
    args = parser.parse_args()

    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    banner("MULTI-AGENT HR SYSTEM — EVALUATION RUNNER")
    print(f"  Agent       : {args.agent.upper()}")
    print(f"  Started     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Dry run     : {args.dry_run}")
    if args.agent in ("weight", "all"):
        print(f"  Consistency : {'SKIP' if args.skip_consistency else f'{args.consistency_runs} runs x 20 JDs'}")
        print(f"  Unseen JDs  : {'SKIP' if args.skip_unseen else '3 LinkedIn JDs'}")
    if args.agent in ("resume", "all"):
        mode = "EXTRACTION + SCORING" if args.resume_run else "SCORING ONLY (--no-run)"
        limit_str = str(args.resume_limit) if args.resume_limit else "all"
        print(f"  Resume mode : {mode}")
        print(f"  Resume limit: {limit_str}")
    if args.agent in ("scoring", "all"):
        s_limit = str(args.scoring_limit) if args.scoring_limit else "all 66"
        s_domain = args.scoring_domain or "all domains"
        print(f"  Scoring pairs : {s_limit}")
        print(f"  Scoring domain: {s_domain}")

    total_start = time.monotonic()
    total_ok = total_fail = 0

    if args.agent == "leave":
        ok, fail = run_leave_pipeline(args)
        total_ok += ok; total_fail += fail

    elif args.agent == "finance":
        ok, fail = run_finance_pipeline(args)
        total_ok += ok; total_fail += fail

    elif args.agent == "weight":
        ok, fail = run_weight_pipeline(args)
        total_ok += ok; total_fail += fail

    elif args.agent == "resume":
        ok, fail = run_resume_pipeline(args)
        total_ok += ok; total_fail += fail

    elif args.agent == "scoring":
        ok, fail = run_scoring_pipeline(args)
        total_ok += ok; total_fail += fail

    elif args.agent == "all":
        print("\n  WARNING: Running all agents uses ~600k+ tokens across multiple days.")
        for fn in (run_leave_pipeline, run_finance_pipeline, run_weight_pipeline, run_resume_pipeline, run_scoring_pipeline):
            ok, fail = fn(args)
            total_ok += ok; total_fail += fail

    total_elapsed = time.monotonic() - total_start
    banner("PIPELINE COMPLETE")
    print(f"  Steps OK   : {total_ok}")
    print(f"  Steps FAIL : {total_fail}")
    print(f"  Total time : {total_elapsed / 60:.1f} min")

    # Print output files
    if not args.dry_run:
        print(f"\n  Output files:")
        dirs_to_check = []
        if args.agent in ("leave", "all"):
            dirs_to_check.append(LEAVE_EVAL_DIR)
        if args.agent in ("finance", "all"):
            dirs_to_check.append(FINANCE_EVAL_DIR)
        if args.agent in ("weight", "all"):
            dirs_to_check.append(WEIGHT_EVAL_DIR)
        if args.agent in ("resume", "all"):
            dirs_to_check.append(RESUME_EVAL_DIR)
        if args.agent in ("scoring", "all"):
            dirs_to_check.append(SCORING_EVAL_DIR)
        for d in dirs_to_check:
            for f in sorted(d.glob("*_eval_*.json")):
                print(f"    {f.relative_to(BASE_DIR)}")
            figs = d / "thesis_figures"
            if figs.exists():
                for f in sorted(figs.glob("evaluation_report.pdf")):
                    print(f"    {f.relative_to(BASE_DIR)}")
    print()


if __name__ == "__main__":
    main()
