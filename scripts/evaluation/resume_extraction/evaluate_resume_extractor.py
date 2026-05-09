"""
Resume Extractor Agent — Full Evaluation Suite

Runs the agent on all 60 annotated resumes and computes thesis-quality metrics.

Metric categories:
  1. Scalar field F1     — exact match on name, email, phone, linkedin, github
  2. List token F1       — normalised set match on skills (technical, tools, soft, languages)
  3. Entity recall       — were GT degrees / jobs found in extracted output?
  4. Section routing     — did certifications, projects, volunteer etc. land in right section?
  5. Anomaly detection   — precision/recall/F1 on expected_flags vs agent flags
  6. Completeness MAE    — mean absolute error between GT completeness and agent completeness
  7. Completeness Pearson r — ranking consistency of completeness scores

Input:
    data/ground_truth/resume_extraction/extraction_ground_truth.jsonl  (29 annotated GT records)
    data/extracted_resumes/**/*.json                                    (agent output)

    If an extracted JSON does not exist for a resume, the agent is run live.

Output:
    evaluations/resume_extraction/resume_eval_{timestamp}.json

Usage:
    python scripts/evaluation/resume_extraction/evaluate_resume_extractor.py
    python scripts/evaluation/resume_extraction/evaluate_resume_extractor.py --no-run
        --no-run  : only score already-extracted JSONs, do not call the agent

Token estimate: ~14k per resume × 60 = ~840k tokens.
Run in batches: use --limit N to process N resumes per session.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR))

GT_JSONL      = BASE_DIR / "data" / "ground_truth" / "resume_extraction" / "ground_truth.jsonl"
RESUMES_ROOT  = BASE_DIR / "data" / "datasets" / "resumes"
EXTRACTED_DIR = BASE_DIR / "data" / "extracted_resumes"
OUT_DIR       = BASE_DIR / "evaluations" / "resume_extraction" / "results"
GROQ_DELAY    = 4.0   # seconds between agent calls

# ── text normalisation for list token F1 ──────────────────────────────────────

def _normalise_token(s: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\s+", " ", s)
    # Simple singularisation: trailing 's' or 'es'
    if s.endswith("es") and len(s) > 4:
        s = s[:-2]
    elif s.endswith("s") and len(s) > 3:
        s = s[:-1]
    return s.strip()

def _normalise_list(items: list[str]) -> set[str]:
    return {_normalise_token(i) for i in items if i and i.strip()}


def _skill_word_tokens(items: list[str]) -> set[str]:
    """Split each skill phrase into individual word tokens (≥2 chars).
    Word-level matching is more robust to naming variants like
    'MS Office' vs 'Microsoft Office' or 'Machine Learning' vs 'ML'."""
    tokens: set[str] = set()
    for item in items:
        if item and item.strip():
            norm = _normalise_token(item)
            for word in norm.split():
                if len(word) >= 2:
                    tokens.add(word)
    return tokens


# ── metric helpers ────────────────────────────────────────────────────────────

def _prf(tp: int, fp: int, fn: int) -> dict:
    """Precision, recall, F1 from raw counts."""
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "fp": fp, "fn": fn}


def scalar_f1(gt_val: str | None, pred_val: str | None) -> int:
    """1 if match (case-insensitive, stripped), 0 otherwise."""
    if not gt_val and not pred_val:
        return 1   # both null — correct
    if not gt_val or not pred_val:
        return 0   # one null — mismatch
    return int(gt_val.strip().lower() == pred_val.strip().lower())


def list_token_f1(gt_list: list[str], pred_list: list[str]) -> dict:
    """Token-normalised set F1 between two lists."""
    gt_set   = _normalise_list(gt_list)
    pred_set = _normalise_list(pred_list)
    tp = len(gt_set & pred_set)
    fp = len(pred_set - gt_set)
    fn = len(gt_set - pred_set)
    return _prf(tp, fp, fn)


def _entity_keys(entity, key_fields: list[str]) -> list[str]:
    """Extract matchable key strings from an entity (dict or plain string)."""
    if isinstance(entity, str):
        return [entity.lower().strip()] if entity.strip() else []
    return [
        str(entity.get(f, "") or "").lower().strip()
        for f in key_fields
        if str(entity.get(f, "") or "").strip()
    ]


def entity_recall(gt_entities: list, pred_entities: list,
                  key_fields: list[str]) -> dict:
    """
    Entity-level recall: what fraction of GT entities appear in predicted?
    Handles both dict entities and plain string entities.
    """
    if not gt_entities:
        return {"recall": 1.0, "matched": 0, "total_gt": 0}

    matched = 0
    for gt_e in gt_entities:
        gt_keys = _entity_keys(gt_e, key_fields)
        if not gt_keys:
            matched += 1   # nothing to match against — count as found
            continue
        found = False
        for pred_e in pred_entities:
            pred_keys = _entity_keys(pred_e, key_fields)
            if any(pk and any(pk in gk or gk in pk for gk in gt_keys)
                   for pk in pred_keys):
                found = True
                break
        if found:
            matched += 1

    recall = matched / len(gt_entities)
    return {"recall": round(recall, 4), "matched": matched,
            "total_gt": len(gt_entities)}


def field_exact_match(gt_val: str | None, pred_val: str | None) -> int:
    """Normalized exact match after lowercasing and punctuation removal.
    Per SmartResume (Zhu et al., 2025): applied to atomic fields (name, email, phone)."""
    def _norm(v):
        if not v:
            return ""
        return re.sub(r"[^\w]", "", v.lower().strip())
    gn, pn = _norm(gt_val), _norm(pred_val)
    if not gn and not pn:
        return 1
    return int(gn == pn)


def substring_match_entity(gt_str: str, pred_str: str) -> bool:
    """Partial substring match for named entities (orgs, titles).
    Per SmartResume: tolerates abbreviations in company/institution names."""
    gt_s  = re.sub(r"[^\w\s]", "", gt_str.lower().strip())
    pred_s = re.sub(r"[^\w\s]", "", pred_str.lower().strip())
    if not gt_s or not pred_s:
        return False
    return gt_s in pred_s or pred_s in gt_s


def anomaly_f1(gt_flags: list[str], pred_flags: list[str]) -> dict:
    """
    Flag-level F1. A flag matches if any GT flag type prefix appears
    in the predicted flag text (case-insensitive).
    e.g. gt "gap: 18-month gap" matches pred "employment gap detected: ..."
    """
    FLAG_TYPES = ["gap", "anomaly", "mismatch", "incomplete", "dates"]

    def _extract_types(flags: list[str]) -> set[str]:
        types = set()
        for f in flags:
            fl = f.lower()
            for ft in FLAG_TYPES:
                if ft in fl:
                    types.add(ft)
        return types

    gt_types   = _extract_types(gt_flags)
    pred_types = _extract_types(pred_flags)

    tp = len(gt_types & pred_types)
    fp = len(pred_types - gt_types)
    fn = len(gt_types - pred_types)
    return _prf(tp, fp, fn)


# ── load ground truth ─────────────────────────────────────────────────────────

def _find_resume_path(file_name: str) -> str:
    """Search resumes dataset folder for a file matching file_name."""
    matches = list(RESUMES_ROOT.rglob(file_name))
    if matches:
        return str(matches[0])
    # Fallback: partial stem match
    stem = Path(file_name).stem.lower()
    for p in RESUMES_ROOT.rglob("*.pdf"):
        if stem[:20] in p.stem.lower():
            return str(p)
    return str(RESUMES_ROOT / file_name)   # best-effort (may not exist)


def _adapt_gt_record(rec: dict) -> dict:
    """
    Convert flat JSONL record to the nested sections/metadata structure
    expected by the scoring functions.
    """
    file_path = _find_resume_path(rec["file_name"])
    return {
        "metadata": {
            "resume_id":      rec["id"],
            "file_path":      file_path,
            "domain":         rec.get("domain", ""),
            "role":           rec.get("role", ""),
            "expected_flags": rec.get("anomalies", []) or [],
            "completeness":   rec.get("completeness"),
        },
        "sections": {
            "basic_info":     rec.get("basic_info", {}) or {},
            "education":      rec.get("education", {}) or {},
            "experience":     rec.get("experience", {}) or {},
            "skills":         rec.get("skills", {}) or {},
            "self_evaluation":rec.get("self_evaluation", {}) or {},
        },
    }


def load_ground_truth() -> list[dict]:
    """Load ground truth from extraction_ground_truth.jsonl."""
    if not GT_JSONL.exists():
        print(f"ERROR: Ground truth file not found: {GT_JSONL}")
        sys.exit(1)
    gts = []
    for line in GT_JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            gts.append(_adapt_gt_record(json.loads(line)))
        except Exception as e:
            print(f"WARNING: Could not load GT record: {e}")
    if not gts:
        print(f"ERROR: No records loaded from {GT_JSONL}")
        sys.exit(1)
    return gts


# ── find or run extraction ────────────────────────────────────────────────────

def get_extracted(gt: dict, run_agent: bool) -> dict | None:
    """
    Find the extracted JSON for this GT entry.
    If not found and run_agent=True, call the agent live.
    """
    source_file = gt["metadata"]["file_path"]
    src = Path(source_file)

    # Look for existing extracted JSON mirroring source structure
    try:
        resumes_root = next(
            p for p in src.parents if p.name in ("resumes", "datasets", "data")
        )
        rel  = src.relative_to(resumes_root)
        stem = re.sub(r"[^\w\s-]", "", src.stem).strip().replace(" ", "_")
        candidate = EXTRACTED_DIR / rel.parent / f"{stem}.json"
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    except Exception:
        pass

    # Also search by filename stem
    for f in EXTRACTED_DIR.rglob(f"*{src.stem[:20]}*.json"):
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            pass

    if not run_agent:
        return None

    # Run agent live
    try:
        from src.agents.resume_extractor_agent import get_resume_extractor
        agent  = get_resume_extractor()
        result = agent.run(
            file_path    = source_file,
            domain       = gt["metadata"].get("domain"),
            role_applied = gt["metadata"].get("role"),
        )
        return json.loads(Path(result.json_path).read_text(encoding="utf-8"))
    except Exception as e:
        print(f"  Agent error for {src.name}: {e}")
        return None


# ── score one resume ──────────────────────────────────────────────────────────

def score_one(gt: dict, extracted: dict) -> dict:
    """
    Compute all metrics for one resume GT vs extracted output.
    Returns a results dict with per-metric scores.
    """
    gt_sec   = gt["sections"]
    pred_sec = extracted.get("sections", {})
    gt_meta  = gt["metadata"]

    gt_bi   = gt_sec.get("basic_info",      {}) or {}
    pred_bi = pred_sec.get("basic_info",     {}) or {}
    gt_ed   = gt_sec.get("education",        {}) or {}
    pred_ed = pred_sec.get("education",      {}) or {}
    gt_ex   = gt_sec.get("experience",       {}) or {}
    pred_ex = pred_sec.get("experience",     {}) or {}
    gt_sk   = gt_sec.get("skills",           {}) or {}
    pred_sk = pred_sec.get("skills",         {}) or {}
    gt_se   = gt_sec.get("self_evaluation",  {}) or {}
    pred_se = pred_sec.get("self_evaluation",{}) or {}

    # ── 1. Scalar field F1 + Field Exact Match Rate ───────────────────────────
    # Scalar F1: case-insensitive equality (existing metric)
    # Field EM Rate: normalized exact match per SmartResume (Zhu et al., 2025)
    # Phone is scored as PRESENCE only — we verify the candidate provided a phone
    # number, not that every digit matches (formatting varies: +92 vs 0, spaces, dashes).
    scalar_fields = ["name", "email", "phone", "linkedin", "github"]
    scalar_scores = {}
    field_em_scores = {}
    for f in scalar_fields:
        if f == "phone":
            # Presence-based: 1 if both have/lack a phone, 0 if one has and other doesn't
            gt_has  = bool(gt_bi.get(f) and str(gt_bi[f]).strip())
            pred_has = bool(pred_bi.get(f) and str(pred_bi[f]).strip())
            scalar_scores[f]   = int(gt_has == pred_has)
            field_em_scores[f] = int(gt_has == pred_has)
        else:
            scalar_scores[f]   = scalar_f1(gt_bi.get(f), pred_bi.get(f))
            field_em_scores[f] = field_exact_match(gt_bi.get(f), pred_bi.get(f))
    scalar_overall   = sum(scalar_scores.values()) / len(scalar_scores)
    field_em_overall = sum(field_em_scores.values()) / len(field_em_scores)

    # ── 2. List token F1 (skills) ─────────────────────────────────────────────
    skill_f1 = {}
    for sk_type in ["technical", "tools", "soft", "languages"]:
        skill_f1[sk_type] = list_token_f1(
            gt_sk.get(sk_type, []) or [],
            pred_sk.get(sk_type, []) or [],
        )
    # Cross-category pooled F1 with word-level token matching.
    # Pooling removes cross-category penalties (skill taxonomy is subjective).
    # Word-level tokens resolve naming variants ("MS Office" ↔ "Microsoft Office").
    all_gt_skills   = []
    all_pred_skills = []
    for sk_type in ["technical", "tools", "soft", "languages"]:
        all_gt_skills.extend(gt_sk.get(sk_type, []) or [])
        all_pred_skills.extend(pred_sk.get(sk_type, []) or [])
    gt_tok   = _skill_word_tokens(all_gt_skills)
    pred_tok = _skill_word_tokens(all_pred_skills)
    tp = len(gt_tok & pred_tok)
    fp = len(pred_tok - gt_tok)
    fn = len(gt_tok - pred_tok)
    skill_f1_pooled  = _prf(tp, fp, fn)
    skill_f1_overall = round(skill_f1_pooled["f1"], 4)

    # ── 3. Entity recall ──────────────────────────────────────────────────────
    degree_recall = entity_recall(
        gt_ed.get("degrees", []) or [],
        pred_ed.get("degrees", []) or [],
        key_fields=["institution", "degree", "title", "field"],
    )
    job_recall = entity_recall(
        gt_ex.get("jobs", []) or [],
        pred_ex.get("jobs", []) or [],
        key_fields=["company", "title"],
    )
    cert_recall = entity_recall(
        gt_ed.get("certifications", []) or [],
        pred_ed.get("certifications", []) or [],
        key_fields=["name"],
    )

    # ── 4. Section routing ────────────────────────────────────────────────────
    # Check that certifications landed in education, not skills
    # Check that projects landed in experience, not education
    routing_checks = {}

    gt_certs  = gt_ed.get("certifications", [])
    pred_certs_in_ed = pred_ed.get("certifications", [])
    pred_certs_in_sk = pred_sk.get("technical", [])  # common misrouting
    if gt_certs:
        routing_checks["certs_in_education"] = int(bool(pred_certs_in_ed))
    else:
        routing_checks["certs_in_education"] = 1  # N/A → pass

    gt_projects   = gt_ex.get("projects", [])
    pred_projects = pred_ex.get("projects", [])
    if gt_projects:
        routing_checks["projects_in_experience"] = int(bool(pred_projects))
    else:
        routing_checks["projects_in_experience"] = 1

    gt_se_text   = (gt_se.get("text") or "").strip()
    pred_se_text = (pred_se.get("text") or "").strip()
    if gt_se_text:
        routing_checks["self_eval_found"] = int(bool(pred_se_text))
    else:
        routing_checks["self_eval_found"] = 1

    routing_score = (sum(routing_checks.values()) / len(routing_checks)
                     if routing_checks else 1.0)

    # ── 5. Anomaly detection F1 ───────────────────────────────────────────────
    gt_flags   = gt_meta.get("expected_flags", []) or []
    pred_flags = extracted.get("metadata", {}).get("flags", []) or []
    anom       = anomaly_f1(gt_flags, pred_flags)

    # ── 6 & 7. Completeness ───────────────────────────────────────────────────
    _gt_comp_raw = gt_meta.get("completeness")
    gt_completeness   = float(_gt_comp_raw) if _gt_comp_raw is not None else None
    pred_completeness = float(
        extracted.get("metadata", {}).get("completeness", 0) or 0
    )
    # Skip MAE when GT completeness is unannotated (None)
    completeness_ae = abs(gt_completeness - pred_completeness) if gt_completeness is not None else None

    # ── overall score ─────────────────────────────────────────────────────────
    # Weighted composite: scalar 30%, entity 30%, routing 20%, skill 15%, completeness 5%
    # Rationale: entity recall and scalar fields are reliable well-defined signals;
    # skill F1 has inherent noise (taxonomy subjectivity, naming variants) so lower weight.
    entity_avg = (degree_recall["recall"] + job_recall["recall"]) / 2
    if completeness_ae is not None:
        comp_score = max(0, 1 - completeness_ae / 100)
        overall = round(
            0.30 * scalar_overall +
            0.15 * skill_f1_overall +
            0.30 * entity_avg +
            0.20 * routing_score +
            0.05 * comp_score,
            4,
        )
    else:
        # No GT completeness — redistribute weight to other metrics
        overall = round(
            0.32 * scalar_overall +
            0.16 * skill_f1_overall +
            0.32 * entity_avg +
            0.20 * routing_score,
            4,
        )

    return {
        "resume_id":     gt_meta.get("resume_id"),
        "file_name":     Path(gt_meta.get("file_path", "")).name,
        "domain":        gt_meta.get("domain"),
        "role":          gt_meta.get("role"),
        # Scalar
        "scalar_fields":   scalar_scores,
        "scalar_overall":  round(scalar_overall, 4),
        # Field Exact Match Rate (SmartResume / Zhu et al. 2025)
        "field_em_scores":  field_em_scores,
        "field_em_overall": round(field_em_overall, 4),
        # Skills
        "skill_f1":          skill_f1,
        "skill_f1_pooled":   skill_f1_pooled,
        "skill_f1_overall":  skill_f1_overall,
        # Entity recall
        "degree_recall":   degree_recall,
        "job_recall":      job_recall,
        "cert_recall":     cert_recall,
        # Routing
        "routing_checks":  routing_checks,
        "routing_score":   round(routing_score, 4),
        # Anomaly
        "anomaly_f1":      anom,
        # Completeness
        "gt_completeness":   gt_completeness,
        "pred_completeness": pred_completeness,
        "completeness_ae":   round(completeness_ae, 2) if completeness_ae is not None else None,
        # Overall
        "overall_score":     overall,
    }


# ── aggregate metrics ─────────────────────────────────────────────────────────

def compute_aggregate(results: list[dict]) -> dict:
    n = len(results)
    if n == 0:
        return {}

    def avg(key, sub=None):
        vals = [r[key][sub] if sub else r[key] for r in results
                if (r[key][sub] if sub else r[key]) is not None]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    # Scalar per field
    scalar_per_field = {}
    field_em_per_field = {}
    for f in ["name", "email", "phone", "linkedin", "github"]:
        vals = [r["scalar_fields"][f] for r in results]
        scalar_per_field[f] = round(sum(vals) / len(vals), 4)
        em_vals = [r["field_em_scores"][f] for r in results]
        field_em_per_field[f] = round(sum(em_vals) / len(em_vals), 4)

    # Skill F1 per type
    skill_per_type = {}
    for sk in ["technical", "tools", "soft", "languages"]:
        vals = [r["skill_f1"][sk]["f1"] for r in results]
        skill_per_type[sk] = round(sum(vals) / len(vals), 4)

    # Completeness Pearson r
    try:
        import numpy as np
        annotated = [(r["gt_completeness"], r["pred_completeness"])
                     for r in results if r["gt_completeness"] is not None]
        gt_c, pred_c = (zip(*annotated) if annotated else ([], []))
        if len(set(gt_c)) > 1 and len(set(pred_c)) > 1:
            pearson_r = round(float(np.corrcoef(gt_c, pred_c)[0, 1]), 4)
        else:
            pearson_r = None
    except Exception:
        pearson_r = None

    # Anomaly aggregate
    anom_tp = sum(r["anomaly_f1"]["tp"] for r in results)
    anom_fp = sum(r["anomaly_f1"]["fp"] for r in results)
    anom_fn = sum(r["anomaly_f1"]["fn"] for r in results)
    anom_agg = _prf(anom_tp, anom_fp, anom_fn)

    # Entity recall averages
    deg_recalls = [r["degree_recall"]["recall"] for r in results]
    job_recalls = [r["job_recall"]["recall"]    for r in results]
    cert_recalls = [r["cert_recall"]["recall"]  for r in results
                    if r["cert_recall"]["total_gt"] > 0]

    return {
        "n_evaluated": n,
        "scalar": {
            "per_field":  scalar_per_field,
            "overall":    avg("scalar_overall"),
        },
        "field_em": {
            "per_field": field_em_per_field,
            "overall":   avg("field_em_overall"),
        },
        "skills": {
            "per_type":   skill_per_type,
            "overall":    avg("skill_f1_overall"),
        },
        "entity_recall": {
            "degrees":       round(sum(deg_recalls)  / len(deg_recalls),  4) if deg_recalls  else 0.0,
            "jobs":          round(sum(job_recalls)  / len(job_recalls),  4) if job_recalls  else 0.0,
            "certifications":round(sum(cert_recalls) / len(cert_recalls), 4) if cert_recalls else None,
        },
        "routing_score":    avg("routing_score"),
        "anomaly_detection": anom_agg,
        "completeness": {
            "mae":       round(sum(r["completeness_ae"] for r in results if r["completeness_ae"] is not None) /
                              max(1, sum(1 for r in results if r["completeness_ae"] is not None)), 2),
            "pearson_r": pearson_r,
            "annotated": sum(1 for r in results if r["completeness_ae"] is not None),
        },
        "overall_score": avg("overall_score"),
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Resume extractor evaluation")
    parser.add_argument("--no-run", action="store_true",
                        help="Do not call agent — only score existing extracted JSONs")
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only first N resumes (for testing)")
    parser.add_argument("--offset", type=int, default=0,
                        help="Skip first N resumes (for batched runs)")
    args = parser.parse_args()

    from datetime import datetime
    print(f"\n{'=' * 65}")
    print(f"  RESUME EXTRACTOR AGENT — EVALUATION SUITE")
    print(f"{'=' * 65}")

    gt_list = load_ground_truth()
    if args.offset:
        gt_list = gt_list[args.offset:]
    if args.limit:
        gt_list = gt_list[:args.limit]

    print(f"  Ground truth files : {len(gt_list)}")
    print(f"  Run agent live     : {not args.no_run}")
    print(f"  Date               : {datetime.now().strftime('%Y-%m-%d')}")
    print()

    results    = []
    skipped    = []
    total_start = time.monotonic()

    for i, gt in enumerate(gt_list):
        fname = Path(gt["metadata"]["file_path"]).name
        print(f"  [{i+1:>3}/{len(gt_list)}] {fname[:50]}")

        if i > 0 and not args.no_run:
            time.sleep(GROQ_DELAY)

        extracted = get_extracted(gt, run_agent=not args.no_run)

        if extracted is None:
            print(f"         -> SKIP (no extraction found)")
            skipped.append(gt["metadata"].get("resume_id"))
            continue

        scores = score_one(gt, extracted)
        results.append(scores)

        print(
            f"         -> overall={scores['overall_score']:.3f} "
            f"scalar={scores['scalar_overall']:.3f} "
            f"skills={scores['skill_f1_overall']:.3f} "
            f"completeness_ae={scores['completeness_ae'] if scores['completeness_ae'] is not None else 'N/A'}"
        )

    elapsed = time.monotonic() - total_start
    agg     = compute_aggregate(results)

    # ── print summary ─────────────────────────────────────────────────────────
    print(f"\n{'=' * 65}")
    print(f"  SUMMARY ({len(results)} evaluated, {len(skipped)} skipped)")
    print(f"{'=' * 65}")
    if agg:
        print(f"  Overall score      : {agg['overall_score']:.4f}")
        print(f"\n  Scalar field F1    : {agg['scalar']['overall']:.4f}")
        for f, v in agg['scalar']['per_field'].items():
            print(f"    {f:<12} : {v:.4f}")
        print(f"\n  Field Exact Match  : {agg['field_em']['overall']:.4f}  [SmartResume/Zhu 2025]")
        for f, v in agg['field_em']['per_field'].items():
            print(f"    {f:<12} : {v:.4f}")
        print(f"\n  Skill F1 (pooled)  : {agg['skills']['overall']:.4f}")
        print(f"  Skill F1 per-type  :")
        for sk, v in agg['skills']['per_type'].items():
            print(f"    {sk:<12} : {v:.4f}")
        er = agg['entity_recall']
        print(f"\n  Entity recall")
        print(f"    degrees      : {er['degrees']:.4f}")
        print(f"    jobs         : {er['jobs']:.4f}")
        if er['certifications'] is not None:
            print(f"    certs        : {er['certifications']:.4f}")
        print(f"\n  Section routing    : {agg['routing_score']:.4f}")
        an = agg['anomaly_detection']
        print(f"\n  Anomaly detection  : P={an['precision']:.4f}  R={an['recall']:.4f}  F1={an['f1']:.4f}")
        cm = agg['completeness']
        print(f"\n  Completeness MAE   : {cm['mae']:.2f} pts")
        if cm['pearson_r'] is not None:
            print(f"  Completeness r     : {cm['pearson_r']:.4f}")
    print(f"\n  Total time         : {elapsed:.1f}s")

    # ── save ──────────────────────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = OUT_DIR / f"resume_eval_{ts}.json"

    output = {
        "metadata": {
            "timestamp":       ts,
            "date":            datetime.now().strftime("%Y-%m-%d"),
            "n_evaluated":     len(results),
            "n_skipped":       len(skipped),
            "total_elapsed_s": round(elapsed, 1),
            "run_agent":       not args.no_run,
        },
        "aggregate": agg,
        "results":   results,
    }

    out_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n  Results saved: {out_path}")
    print(f"{'=' * 65}\n")


if __name__ == "__main__":
    main()
