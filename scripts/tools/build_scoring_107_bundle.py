"""
Build canonical 107-pair (40 GT2 + 67 original) evaluation bundles:
  - Few-shot and zero-shot JSONL (GT + predictions + metadata)
  - Full scoring_eval_*.json for visualize_results / generate_report

Sources:
  GT:   data/ground_truth/scoring/test_gt2_40pairs.jsonl, test.jsonl
  In:   data/ground_truth/scoring/input_gt2_40pairs.jsonl, input.jsonl
  Few:  evaluations/scoring/results/current_67/scoring_eval_67pairs_few_shot_patched_top12_merged.json
        + evaluations/scoring/results/current_40/scoring_eval_40pairs_few_shot_20260422_182044.json
  Zero: evaluations/scoring/results/scoring_eval_67pairs_zero_shot_20260423_011021.json
        + evaluations/scoring/results/scoring_eval_40pairs_zero_shot_20260422_221935.json
  PDF:  GT2 manual_pdf_path from scoring_gt2_resume_sections_40pairs.jsonl
        67: mapped_pdf_path on per_pair rows

Run: python scripts/tools/build_scoring_107_bundle.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "evaluate_scoring_agent",
    ROOT / "scripts" / "evaluation" / "scoring" / "evaluate_scoring_agent.py",
)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
compute_metrics = _mod.compute_metrics

OUT_DIR = ROOT / "evaluations" / "scoring" / "results" / "final_bundle"

GT2_TEST = ROOT / "data" / "ground_truth" / "scoring" / "test_gt2_40pairs.jsonl"
GT67_TEST = ROOT / "data" / "ground_truth" / "scoring" / "test.jsonl"
IN_GT2 = ROOT / "data" / "ground_truth" / "scoring" / "input_gt2_40pairs.jsonl"
IN67 = ROOT / "data" / "ground_truth" / "scoring" / "input.jsonl"
GT2_RESUME = ROOT / "data" / "ground_truth" / "resume_extraction" / "scoring_gt2_resume_sections_40pairs.jsonl"

FEW67 = ROOT / "evaluations" / "scoring" / "results" / "current_67" / "scoring_eval_67pairs_few_shot_patched_top12_merged.json"
FEW40 = ROOT / "evaluations" / "scoring" / "results" / "current_40" / "scoring_eval_40pairs_few_shot_20260422_182044.json"
ZERO67 = ROOT / "evaluations" / "scoring" / "results" / "scoring_eval_67pairs_zero_shot_20260423_011021.json"
ZERO40 = ROOT / "evaluations" / "scoring" / "results" / "scoring_eval_40pairs_zero_shot_20260422_221935.json"

IT_DOMAINS = frozenset(
    {
        "python",
        "mern_stack",
        "computer_vision",
        "data_science",
        "nlp",
        "java",
        "devops",
        "data_engineering",
    }
)


def _load_jsonl_map(path: Path, key: str = "id") -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[r[key]] = r
    return out


def _domain_top(domain: str) -> str:
    d = (domain or "").lower().strip()
    if d == "hr":
        return "hr"
    if d == "finance":
        return "finance"
    if d in IT_DOMAINS:
        return "it"
    return "other"


def _seniority_bucket(role: str) -> str:
    t = (role or "").lower()
    if any(x in t for x in ("junior", "entry", "graduate", "intern", "fresh")):
        return "junior"
    if any(x in t for x in ("senior", "lead", "principal", "head", "director", "staff")):
        return "senior"
    if "mid" in t:
        return "mid"
    return "unspecified"


def _pair_type_from_id(pair_id: str, manifest: dict | None) -> str:
    if manifest and manifest.get("pair_type"):
        return str(manifest["pair_type"])
    pid = str(pair_id)
    if pid.startswith("cross_"):
        return "cross_domain"
    if pid.startswith("gt2_"):
        return str((manifest or {}).get("pair_type") or "matched_seniority")
    return "matched"


def _pdf_for_pair(pair_id: str, row: dict, gt2_pdf: dict[str, str]) -> str:
    p = (row.get("mapped_pdf_path") or "").strip()
    if p:
        return p
    if pair_id in gt2_pdf:
        return gt2_pdf[pair_id]
    return ""


def _enrich_row(
    row: dict,
    gt: dict[str, dict],
    manifest: dict[str, dict],
    gt2_pdf: dict[str, str],
) -> dict:
    pid = row["pair_id"]
    man = manifest.get(pid, {})
    dom = row.get("domain") or man.get("domain") or "unknown"
    role = row.get("jd_role") or man.get("role_title") or ""
    grec = gt.get(pid, {})
    pdf = _pdf_for_pair(pid, row, gt2_pdf)
    enriched = dict(row)
    enriched["_domain"] = dom
    enriched["_pair_type"] = _pair_type_from_id(pid, man)
    enriched["domain_top"] = _domain_top(dom)
    enriched["seniority_bucket"] = _seniority_bucket(role)
    enriched["mapped_pdf_path_resolved"] = pdf
    enriched["source_subset"] = "gt2_40" if str(pid).startswith("gt2_") else "orig_67"
    if man.get("resume_text"):
        enriched["resume_text_len"] = len(str(man["resume_text"]))
    if grec:
        enriched["gt_section_scores"] = grec.get("section_scores", {})
        enriched["gt_weights"] = grec.get("weights") or man.get("weights")
    return enriched


def _build_gt_union() -> dict[str, dict]:
    merged = ROOT / "data" / "ground_truth" / "scoring" / "test_107_with_scores.jsonl"
    if merged.exists():
        return _load_jsonl_map(merged)
    g: dict[str, dict] = {}
    for path in (GT2_TEST, GT67_TEST):
        g.update(_load_jsonl_map(Path(path)))
    return g


def _build_manifest_union() -> dict[str, dict]:
    merged = ROOT / "data" / "ground_truth" / "scoring" / "input_107_no_scores.jsonl"
    if merged.exists():
        return _load_jsonl_map(merged)
    m: dict[str, dict] = {}
    for path in (IN_GT2, IN67):
        m.update(_load_jsonl_map(Path(path)))
    return m


def _gt2_pdf_map() -> dict[str, str]:
    mp: dict[str, str] = {}
    for line in Path(GT2_RESUME).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        pid = r.get("id")
        p = (r.get("manual_pdf_path") or "").strip()
        if pid and p:
            mp[pid] = p
    return mp


def _merge_per_pair(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        for r in data.get("per_pair", []):
            pid = r.get("pair_id")
            if not pid or pid in seen:
                continue
            seen.add(pid)
            rows.append(dict(r))
    return rows


def _build_eval_json(
    mode: str,
    per_pair: list[dict],
    gt: dict[str, dict],
    manifest: dict[str, dict],
    gt2_pdf: dict[str, str],
    model: str,
) -> dict:
    for r in per_pair:
        r["_domain"] = r.get("domain") or manifest.get(r["pair_id"], {}).get("domain") or "unknown"
        r["_pair_type"] = _pair_type_from_id(r["pair_id"], manifest.get(r["pair_id"]))
        if not r.get("mapped_pdf_path"):
            r["mapped_pdf_path"] = _pdf_for_pair(r["pair_id"], r, gt2_pdf)

    metrics = compute_metrics(per_pair, gt)
    return {
        "run_info": {
            "eval_mode": mode,
            "n_pairs": len(per_pair),
            "model": model,
            "dataset": "107_hr_annotated (40 GT2 + 67 original)",
            "gt_source": "HR-provided test_gt2_40pairs.jsonl + test.jsonl",
        },
        "metrics": metrics,
        "consistency": {},
        "per_pair": per_pair,
    }


def _write_jsonl(path: Path, rows: list[dict], gt: dict[str, dict], manifest: dict[str, dict], gt2_pdf: dict[str, str]) -> None:
    lines = []
    for r in rows:
        er = _enrich_row(r, gt, manifest, gt2_pdf)
        pid = er["pair_id"]
        g = gt.get(pid, {})
        m = manifest.get(pid, {})
        record = {
            "pair_id": pid,
            "source_subset": er["source_subset"],
            "domain": er.get("domain"),
            "domain_top": er["domain_top"],
            "seniority_bucket": er["seniority_bucket"],
            "pair_type": er["_pair_type"],
            "candidate_name": er.get("candidate_name") or g.get("candidate_name"),
            "jd_role": er.get("jd_role") or g.get("jd_role") or m.get("role_title"),
            "mapped_pdf_path": er.get("mapped_pdf_path_resolved") or er.get("mapped_pdf_path", ""),
            "weights": m.get("weights") or g.get("weights"),
            "gt": {
                "overall": g.get("overall"),
                "fit_level": g.get("fit_level"),
                "section_scores": g.get("section_scores", {}),
            },
            "pred": {
                "overall": er.get("pred_overall"),
                "fit_level": er.get("pred_fit_level"),
                "section_scores": er.get("pred_section_scores", {}),
                "confidence": er.get("pred_confidence"),
                "few_shot_used": er.get("pred_few_shot_used"),
                "retrieved_examples": er.get("pred_retrieved_examples_count"),
            },
            "error": er.get("error"),
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gt = _build_gt_union()
    manifest = _build_manifest_union()
    gt2_pdf = _gt2_pdf_map()

    few_rows = _merge_per_pair([FEW67, FEW40])
    zero_rows = _merge_per_pair([ZERO67, ZERO40])

    model = "llama-3.3-70b-versatile"
    few_eval = _build_eval_json("few_shot", few_rows, gt, manifest, gt2_pdf, model)
    zero_eval = _build_eval_json("zero_shot", zero_rows, gt, manifest, gt2_pdf, model)

    few_json = OUT_DIR / "scoring_eval_107pairs_few_shot_combined.json"
    zero_json = OUT_DIR / "scoring_eval_107pairs_zero_shot_combined.json"
    few_json.write_text(json.dumps(few_eval, ensure_ascii=False, indent=2), encoding="utf-8")
    zero_json.write_text(json.dumps(zero_eval, ensure_ascii=False, indent=2), encoding="utf-8")

    _write_jsonl(OUT_DIR / "scoring_107pairs_few_shot_gt_and_pred.jsonl", few_rows, gt, manifest, gt2_pdf)
    _write_jsonl(OUT_DIR / "scoring_107pairs_zero_shot_gt_and_pred.jsonl", zero_rows, gt, manifest, gt2_pdf)

    summary = {
        "few_shot_overall_mae": few_eval["metrics"]["overall"]["mae"],
        "few_shot_n_scored": few_eval["metrics"]["overall"]["n_scored"],
        "zero_shot_overall_mae": zero_eval["metrics"]["overall"]["mae"],
        "zero_shot_n_scored": zero_eval["metrics"]["overall"]["n_scored"],
        "few_json": str(few_json),
        "zero_json": str(zero_json),
    }
    (OUT_DIR / "bundle_107_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
