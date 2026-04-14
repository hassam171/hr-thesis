"""
Resume Scoring Agent — Full Evaluation Suite

Evaluates the ResumeScoringAgent on human-annotated ground-truth pairs.

Train/test split
----------------
  scoring_few_shot.jsonl — 15 seed pairs used to pre-populate ChromaDB
                           (seeded by scripts/tools/seed_scoring_examples.py)
  scoring_gt.jsonl       — 51 held-out pairs used for evaluation
                           (seed pair_ids are excluded automatically)

Two evaluation modes (matching weight agent ablation design):
  Few-shot  (default) — agent calls retrieve_scoring_examples, gets calibration
                        from the 15 ChromaDB seeds
  Zero-shot (--zero-shot) — retrieve_scoring_examples is disabled, agent scores
                            using JD requirements alone (no calibration examples)

Metrics computed
----------------
  Overall (aggregate):
    MAE        — Mean Absolute Error (overall score vs GT)
    ME         — Mean Error / bias (positive = agent overscores)
    Pearson r  — ranking correlation with GT overall scores
    RMSE       — Root Mean Squared Error
    Exact      — % of pairs where fit_level matches GT exactly
    Within-1   — % where fit_level is within 1 band of GT
    Tier Match — % where university_tier matches GT

  Per section (basic_info / education / experience / skills / self_evaluation):
    MAE, ME, Pearson r

  Per domain (finance / hr / python):
    MAE, Pearson r, Exact fit match

  By pair type (matched vs mismatched):
    MAE, Pearson r

  Tool behaviour:
    Few-shot used %, ChromaDB weights %, avg confidence, high-confidence %

Results saved to:
    evaluations/scoring/scoring_eval_{N}pairs_{mode}_{timestamp}.json

Usage:
    # Few-shot eval on 51 held-out pairs (default)
    python scripts/evaluation/scoring/evaluate_scoring_agent.py

    # Zero-shot ablation
    python scripts/evaluation/scoring/evaluate_scoring_agent.py --zero-shot

    # Quick sanity check — first 6 held-out pairs
    python scripts/evaluation/scoring/evaluate_scoring_agent.py --limit 6

    # Domain subset
    python scripts/evaluation/scoring/evaluate_scoring_agent.py --domain finance

    # Use actual file paths instead of text sections (slower)
    python scripts/evaluation/scoring/evaluate_scoring_agent.py --use-files

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.agents.resume_scoring_agent import ResumeScoringAgent, ScoringResult, FIT_BANDS
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── paths ──────────────────────────────────────────────────────────────────────
GT_DIR           = Config.GROUND_TRUTH_DIR.parent / "scoring"
PAIRS_MANIFEST   = GT_DIR / "pairs_manifest.jsonl"
SCORING_GT       = GT_DIR / "scoring_gt.jsonl"
FEW_SHOT_FILE    = GT_DIR / "scoring_few_shot.jsonl"
EVAL_OUT_DIR     = Path("evaluations") / "scoring"

SECTIONS       = ["basic_info", "skills", "experience", "education", "self_evaluation"]
GROQ_DELAY     = Config.GROQ_REQUEST_DELAY

FIT_LEVELS_ORDERED = [
    "Poor Fit",
    "Weak Fit",
    "Moderate Fit",
    "Good Fit",
    "Excellent Fit",
]


# ── data loading ───────────────────────────────────────────────────────────────

def load_manifest() -> dict[str, dict]:
    """Returns {pair_id: manifest_record}."""
    records = {}
    with open(PAIRS_MANIFEST, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            records[rec["pair_id"]] = rec
    return records


def load_ground_truth() -> dict[str, dict]:
    """Returns {pair_id: gt_record}."""
    records = {}
    with open(SCORING_GT, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            records[rec["pair_id"]] = rec
    return records


def load_seed_pair_ids() -> set[str]:
    """Return pair_ids used as few-shot seeds — excluded from evaluation."""
    if not FEW_SHOT_FILE.exists():
        return set()
    ids = set()
    with open(FEW_SHOT_FILE, encoding="utf-8") as f:
        for line in f:
            ids.add(json.loads(line)["pair_id"])
    return ids


def _resume_to_text(resume: dict) -> str:
    """Convert the manifest resume dict to a readable text block for the agent."""
    parts = []
    # basic_info
    bi = resume.get("basic_info", {})
    if bi:
        parts.append("BASIC INFO:")
        for k, v in bi.items():
            if v:
                parts.append(f"  {k}: {v}")

    # education
    edu = resume.get("education", {})
    if edu:
        parts.append("\nEDUCATION:")
        if isinstance(edu, list):
            for e in edu:
                parts.append(f"  {e}")
        elif isinstance(edu, dict):
            for k, v in edu.items():
                if v:
                    parts.append(f"  {k}: {v}")

    # experience
    exp = resume.get("experience", {})
    if exp:
        parts.append("\nEXPERIENCE:")
        if isinstance(exp, list):
            for e in exp:
                parts.append(f"  {e}")
        elif isinstance(exp, dict):
            for k, v in exp.items():
                if v:
                    parts.append(f"  {k}: {v}")

    # skills
    skills = resume.get("skills", {})
    if skills:
        parts.append("\nSKILLS:")
        if isinstance(skills, list):
            parts.append("  " + ", ".join(skills))
        elif isinstance(skills, dict):
            for k, v in skills.items():
                if v:
                    parts.append(f"  {k}: {v}")

    # self_evaluation
    self_ev = resume.get("self_evaluation", {})
    if self_ev:
        parts.append("\nSELF EVALUATION:")
        if isinstance(self_ev, dict):
            for k, v in self_ev.items():
                if v:
                    parts.append(f"  {k}: {v}")
        else:
            parts.append(f"  {self_ev}")

    return "\n".join(parts)


# ── metric helpers ─────────────────────────────────────────────────────────────

def fit_band_index(fit_level: str) -> int:
    """0 = Poor Fit, 4 = Excellent Fit."""
    try:
        return FIT_LEVELS_ORDERED.index(fit_level)
    except ValueError:
        return -1


def fit_exact_match(pred: str, gt: str) -> bool:
    return pred.strip().lower() == gt.strip().lower()


def fit_within_one(pred: str, gt: str) -> bool:
    pi = fit_band_index(pred)
    gi = fit_band_index(gt)
    if pi < 0 or gi < 0:
        return False
    return abs(pi - gi) <= 1


def pearson_r(a: list[float], b: list[float]) -> float:
    if len(a) < 2:
        return float("nan")
    try:
        from scipy.stats import pearsonr as _pearsonr
        r, _ = _pearsonr(a, b)
        return round(float(r), 4)
    except Exception:
        return float("nan")


def mae(errors: list[float]) -> float:
    if not errors:
        return float("nan")
    return round(float(np.mean(np.abs(errors))), 4)


def me(errors: list[float]) -> float:
    if not errors:
        return float("nan")
    return round(float(np.mean(errors)), 4)


def rmse(errors: list[float]) -> float:
    if not errors:
        return float("nan")
    return round(float(np.sqrt(np.mean(np.square(errors)))), 4)


# ── evaluation runner ──────────────────────────────────────────────────────────

def run_pair(
    agent: ResumeScoringAgent,
    pair_id: str,
    manifest: dict,
    use_files: bool,
    zero_shot: bool = False,
) -> dict:
    """
    Run the agent on one GT pair and return a result dict with:
      pair_id, pred_overall, pred_fit_level, pred_section_scores,
      pred_university_tier, pred_confidence, pred_confidence_level,
      tools_called, latency_ms, error (if any)
    """
    resume_data = manifest.get("resume", {})
    jd_text     = manifest.get("jd_text", "")
    jd_role     = manifest.get("jd_role", "")

    try:
        if use_files:
            # Use actual file parsing — requires file_path in manifest
            file_path = resume_data.get("file_path", "")
            if not file_path or not Path(file_path).exists():
                raise FileNotFoundError(f"Resume file not found: {file_path}")
            result = agent.run(
                message=f"Score this candidate for the role: {jd_role}",
                user_id=1,
                user_role="HR",
                resume_file_path=file_path,
                jd_text=jd_text,
                role_title=jd_role,
                zero_shot=zero_shot,
            )
        else:
            # Use text sections from manifest (faster, no file I/O)
            resume_text = _resume_to_text(resume_data)

            # Patch agent via a temp file write (agent expects file_path or candidate_id)
            import tempfile, os
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False, encoding="utf-8"
            ) as tmp:
                tmp.write(resume_text)
                tmp_path = tmp.name

            try:
                result = agent.run(
                    message=f"Score this candidate for the role: {jd_role}",
                    user_id=1,
                    user_role="HR",
                    resume_file_path=tmp_path,
                    jd_text=jd_text,
                    role_title=jd_role,
                    zero_shot=zero_shot,
                )
            finally:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

        return {
            "pair_id":              pair_id,
            "pred_overall":         result.overall,
            "pred_fit_level":       result.fit_level,
            "pred_section_scores":  result.section_scores,
            "pred_university_tier": result.university_tier,
            "pred_confidence":      result.confidence,
            "pred_confidence_level": result.confidence_level,
            "pred_weights":         result.weights,
            "pred_jd_match_source": result.jd_match_source,
            "pred_few_shot_used":   result.few_shot_used,
            "pred_reasoning":       result.reasoning[:200],
            "latency_ms":           result.latency_ms,
            "error":                None,
        }

    except Exception as exc:
        logger.error(f"Agent run failed for {pair_id}: {exc}", exc_info=True)
        return {
            "pair_id":              pair_id,
            "pred_overall":         None,
            "pred_fit_level":       None,
            "pred_section_scores":  {},
            "pred_university_tier": None,
            "pred_confidence":      None,
            "pred_confidence_level": None,
            "pred_weights":         {},
            "pred_jd_match_source": None,
            "pred_few_shot_used":   False,
            "pred_reasoning":       "",
            "latency_ms":           0,
            "error":                str(exc),
        }


# ── aggregate metrics ──────────────────────────────────────────────────────────

def compute_metrics(results: list[dict], gt: dict[str, dict]) -> dict:
    """Compute all evaluation metrics from a list of run_pair() results."""
    paired = [r for r in results if r["error"] is None and r["pred_overall"] is not None]
    failed = [r for r in results if r["error"] is not None]

    # ── overall metrics ────────────────────────────────────────────────────────
    overall_errors = [
        r["pred_overall"] - gt[r["pair_id"]]["overall"]
        for r in paired
    ]
    gt_overalls = [gt[r["pair_id"]]["overall"] for r in paired]
    pr_overalls = [r["pred_overall"] for r in paired]

    exact_matches   = sum(1 for r in paired if fit_exact_match(r["pred_fit_level"], gt[r["pair_id"]]["fit_level"]))
    within1_matches = sum(1 for r in paired if fit_within_one(r["pred_fit_level"], gt[r["pair_id"]]["fit_level"]))
    tier_matches    = sum(
        1 for r in paired
        if r["pred_university_tier"] == gt[r["pair_id"]].get("university_tier")
    )

    n = len(paired)

    overall = {
        "n_total":     len(results),
        "n_scored":    n,
        "n_failed":    len(failed),
        "failure_rate": round(len(failed) / len(results) * 100, 1) if results else 0,
        "mae":         mae(overall_errors),
        "me":          me(overall_errors),
        "rmse":        rmse(overall_errors),
        "pearson_r":   pearson_r(pr_overalls, gt_overalls),
        "exact_fit_pct":   round(exact_matches / n * 100, 1) if n else 0,
        "within1_fit_pct": round(within1_matches / n * 100, 1) if n else 0,
        "tier_match_pct":  round(tier_matches / n * 100, 1) if n else 0,
        "avg_confidence":  round(float(np.mean([r["pred_confidence"] for r in paired])), 4) if paired else 0,
        "avg_latency_ms":  round(float(np.mean([r["latency_ms"] for r in paired])), 1) if paired else 0,
    }

    # ── per section ────────────────────────────────────────────────────────────
    per_section = {}
    for section in SECTIONS:
        sec_errors = []
        sec_preds  = []
        sec_gts    = []
        for r in paired:
            gt_rec = gt[r["pair_id"]]
            gt_scores = gt_rec.get("scores", {})
            pred_scores = r.get("pred_section_scores", {})
            if section in gt_scores and section in pred_scores:
                diff = pred_scores[section] - gt_scores[section]
                sec_errors.append(diff)
                sec_preds.append(pred_scores[section])
                sec_gts.append(gt_scores[section])

        per_section[section] = {
            "mae":       mae(sec_errors),
            "me":        me(sec_errors),
            "pearson_r": pearson_r(sec_preds, sec_gts),
        }

    # ── per domain ────────────────────────────────────────────────────────────
    domain_groups: dict[str, list] = {}
    for r in paired:
        # Get domain from manifest (we need to look it up via pair manifest)
        domain = r.get("_domain", "unknown")
        domain_groups.setdefault(domain, []).append(r)

    per_domain = {}
    for domain, group in domain_groups.items():
        errs = [r["pred_overall"] - gt[r["pair_id"]]["overall"] for r in group]
        preds = [r["pred_overall"] for r in group]
        gts_d = [gt[r["pair_id"]]["overall"] for r in group]
        ex = sum(1 for r in group if fit_exact_match(r["pred_fit_level"], gt[r["pair_id"]]["fit_level"]))
        per_domain[domain] = {
            "n":           len(group),
            "mae":         mae(errs),
            "pearson_r":   pearson_r(preds, gts_d),
            "exact_fit_pct": round(ex / len(group) * 100, 1) if group else 0,
        }

    # ── by pair type ──────────────────────────────────────────────────────────
    type_groups: dict[str, list] = {}
    for r in paired:
        pt = r.get("_pair_type", "unknown")
        type_groups.setdefault(pt, []).append(r)

    per_pair_type = {}
    for pt, group in type_groups.items():
        errs = [r["pred_overall"] - gt[r["pair_id"]]["overall"] for r in group]
        preds = [r["pred_overall"] for r in group]
        gts_pt = [gt[r["pair_id"]]["overall"] for r in group]
        per_pair_type[pt] = {
            "n":         len(group),
            "mae":       mae(errs),
            "pearson_r": pearson_r(preds, gts_pt),
        }

    # ── tool behaviour ────────────────────────────────────────────────────────
    few_shot_count = sum(1 for r in paired if r.get("pred_few_shot_used"))
    chroma_count   = sum(1 for r in paired if r.get("pred_jd_match_source") == "chromadb")
    avg_conf       = round(float(np.mean([r["pred_confidence"] for r in paired])), 4) if paired else 0

    tool_behaviour = {
        "few_shot_used_pct":       round(few_shot_count / n * 100, 1) if n else 0,
        "chromadb_weights_pct":    round(chroma_count / n * 100, 1) if n else 0,
        "avg_confidence":          avg_conf,
        "high_confidence_pct":     round(
            sum(1 for r in paired if r["pred_confidence_level"] in ("high", "very_high")) / n * 100, 1
        ) if n else 0,
    }

    return {
        "overall":       overall,
        "per_section":   per_section,
        "per_domain":    per_domain,
        "per_pair_type": per_pair_type,
        "tool_behaviour": tool_behaviour,
    }


# ── printing ───────────────────────────────────────────────────────────────────

def print_metrics(metrics: dict, model: str) -> None:
    o = metrics["overall"]
    print("\n" + "=" * 65)
    print("  RESUME SCORING AGENT — EVALUATION RESULTS")
    print(f"  Model : {model}")
    print("=" * 65)

    print(f"\n  Pairs scored    : {o['n_scored']} / {o['n_total']}")
    print(f"  Failures        : {o['n_failed']}  ({o['failure_rate']}%)")

    print("\n  --- OVERALL ACCURACY ---")
    print(f"  MAE (overall)   : {o['mae']:.4f}")
    print(f"  ME  (bias)      : {o['me']:+.4f}  (+ = overscore, - = underscore)")
    print(f"  RMSE            : {o['rmse']:.4f}")
    print(f"  Pearson r       : {o['pearson_r']:.4f}")
    print(f"  Fit exact       : {o['exact_fit_pct']:.1f}%")
    print(f"  Fit within-1    : {o['within1_fit_pct']:.1f}%")
    print(f"  Tier match      : {o['tier_match_pct']:.1f}%")

    print("\n  --- PER SECTION ---")
    print(f"  {'Section':<20} {'MAE':>7} {'ME':>8} {'Pearson r':>10}")
    print("  " + "-" * 47)
    for sec, sm in metrics["per_section"].items():
        print(f"  {sec:<20} {sm['mae']:>7.4f} {sm['me']:>+8.4f} {sm['pearson_r']:>10.4f}")

    print("\n  --- PER DOMAIN ---")
    print(f"  {'Domain':<15} {'N':>4} {'MAE':>7} {'Pearson r':>10} {'Exact Fit':>10}")
    print("  " + "-" * 50)
    for dom, dm in metrics["per_domain"].items():
        print(f"  {dom:<15} {dm['n']:>4} {dm['mae']:>7.4f} {dm['pearson_r']:>10.4f} {dm['exact_fit_pct']:>9.1f}%")

    print("\n  --- BY PAIR TYPE ---")
    for pt, pm in metrics["per_pair_type"].items():
        print(f"  {pt:<15}: N={pm['n']}  MAE={pm['mae']:.4f}  r={pm['pearson_r']:.4f}")

    print("\n  --- TOOL BEHAVIOUR ---")
    tb = metrics["tool_behaviour"]
    print(f"  Few-shot used   : {tb['few_shot_used_pct']:.1f}%")
    print(f"  ChromaDB weights: {tb['chromadb_weights_pct']:.1f}%")
    print(f"  Avg confidence  : {tb['avg_confidence']:.4f}")
    print(f"  High confidence : {tb['high_confidence_pct']:.1f}%")
    print()


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Resume Scoring Agent")
    parser.add_argument("--zero-shot", action="store_true",
                        help="Ablation: disable retrieve_scoring_examples (no few-shot calibration)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only first N held-out pairs (default: all ~51)")
    parser.add_argument("--domain", type=str, default=None,
                        choices=["finance", "hr", "python"],
                        help="Evaluate only this domain subset")
    parser.add_argument("--use-files", action="store_true",
                        help="Use actual resume file parsing (slower). Default: text-only mode")
    parser.add_argument("--delay", type=float, default=GROQ_DELAY,
                        help=f"Delay in seconds between agent calls (default: {GROQ_DELAY})")
    args = parser.parse_args()

    manifest   = load_manifest()
    gt         = load_ground_truth()
    seed_ids   = load_seed_pair_ids()

    mode_label = "zero_shot" if args.zero_shot else "few_shot"
    print(f"\n  Evaluation mode : {mode_label.upper()}")
    print(f"  Seed pairs      : {len(seed_ids)} (excluded from eval — used for ChromaDB seeding)")

    # Build held-out eval set (exclude seed pairs)
    pairs = [pid for pid in manifest if pid not in seed_ids]
    if args.domain:
        pairs = [p for p in pairs if manifest[p].get("jd_domain", "").lower() == args.domain.lower()]
        print(f"  Domain filter   : '{args.domain}' -> {len(pairs)} pairs")
    if args.limit:
        pairs = pairs[: args.limit]
        print(f"  Limit           : {args.limit} pairs")

    missing_gt = [p for p in pairs if p not in gt]
    if missing_gt:
        print(f"  WARNING: {len(missing_gt)} pairs have no GT record — skipped")
        pairs = [p for p in pairs if p in gt]

    total = len(pairs)
    print(f"  Eval pairs      : {total}")
    print(f"  Input mode      : {'file-parsing' if args.use_files else 'text-sections (faster)'}")
    print(f"  Delay           : {args.delay}s between calls")

    agent = ResumeScoringAgent()
    results: list[dict] = []
    start_time = datetime.now()

    for i, pair_id in enumerate(pairs, 1):
        manifest_rec = manifest[pair_id]
        print(f"\n  [{i:02d}/{total}] {pair_id}  "
              f"resume={manifest_rec.get('resume_id')}  "
              f"jd={manifest_rec.get('jd_id')}  "
              f"domain={manifest_rec.get('jd_domain')}  "
              f"type={manifest_rec.get('pair_type')}")

        result = run_pair(
            agent, pair_id, manifest_rec,
            use_files=args.use_files,
            zero_shot=args.zero_shot,
        )

        # Attach metadata for aggregation
        result["_domain"]    = manifest_rec.get("jd_domain", "unknown")
        result["_pair_type"] = manifest_rec.get("pair_type", "unknown")

        if result["error"]:
            print(f"    ERROR: {result['error']}")
        else:
            gt_rec = gt[pair_id]
            pred_o = result["pred_overall"]
            gt_o   = gt_rec["overall"]
            err    = pred_o - gt_o
            exact  = fit_exact_match(result["pred_fit_level"], gt_rec["fit_level"])
            print(f"    Pred: {pred_o:.2f} / GT: {gt_o:.2f}  err={err:+.2f}  "
                  f"fit: {result['pred_fit_level']} / {gt_rec['fit_level']}  "
                  f"exact={exact}  conf={result['pred_confidence']:.3f}  "
                  f"few_shot={result['pred_few_shot_used']}")

        results.append(result)

        if i < total:
            time.sleep(args.delay)

    # ── compute metrics ────────────────────────────────────────────────────────
    metrics = compute_metrics(results, gt)

    model_name = "llama-3.3-70b-versatile"
    try:
        model_name = Config.GROQ_MODEL
    except Exception:
        pass

    print_metrics(metrics, model_name)

    # ── save results ───────────────────────────────────────────────────────────
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = EVAL_OUT_DIR / f"scoring_eval_{len(results)}pairs_{mode_label}_{ts}.json"

    output = {
        "run_info": {
            "timestamp":      ts,
            "model":          model_name,
            "eval_mode":      mode_label,
            "n_pairs":        len(results),
            "n_gt_total":     len(gt),
            "n_seed_excluded": len(seed_ids),
            "domain_filter":  args.domain,
            "input_mode":     "file_parsing" if args.use_files else "text_sections",
            "duration_min":   round((datetime.now() - start_time).total_seconds() / 60, 1),
        },
        "metrics":  metrics,
        "per_pair": [
            {
                "pair_id":    r["pair_id"],
                "gt_overall": gt.get(r["pair_id"], {}).get("overall"),
                "gt_fit":     gt.get(r["pair_id"], {}).get("fit_level"),
                "gt_scores":  gt.get(r["pair_id"], {}).get("scores", {}),
                "gt_tier":    gt.get(r["pair_id"], {}).get("university_tier"),
                **{k: v for k, v in r.items() if not k.startswith("_")},
            }
            for r in results
        ],
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"  Results saved to: {out_file}")
    print()


if __name__ == "__main__":
    main()
