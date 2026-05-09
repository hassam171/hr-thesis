"""
Build artefacts for the 107-pair *reference* scoring report:
  - Recompute metrics with recruitment domains HR / IT / Finance only.
  - Attach the 10-pair few-shot consistency block (same scoring contract; separate run).
  - Write `scoring_107_reference_bundle.json` for visualize_107_reference_report.py
    and generate_report_107_reference.py.
  - Write `pipeline_eval_107_manifest.jsonl` (PDF path + JD + GT) for end-to-end pipeline eval.

Run: python scripts/tools/build_scoring_107_reference_bundle.py
"""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "evaluations" / "scoring" / "results" / "final_bundle"
FEW_107 = OUT_DIR / "scoring_eval_107pairs_few_shot_combined.json"
ZERO_107 = OUT_DIR / "scoring_eval_107pairs_zero_shot_combined.json"
FEW_ACTIVE = ROOT / "evaluations" / "scoring" / "results" / "scoring_eval_107_final_few_shot.json"
ZERO_ACTIVE = ROOT / "evaluations" / "scoring" / "results" / "scoring_eval_107_final_zero_shot.json"
CONSISTENCY_JSON = (
    ROOT / "evaluations" / "scoring" / "results" / "scoring_eval_10pairs_few_shot_consistency3_20260423_022204.json"
)
CONSISTENCY_ACTIVE = ROOT / "evaluations" / "scoring" / "results" / "scoring_eval_consistency_final_10pairs.json"
BUNDLE_OUT = OUT_DIR / "scoring_107_reference_bundle.json"
MANIFEST_OUT = OUT_DIR / "pipeline_eval_107_manifest.jsonl"

_spec = importlib.util.spec_from_file_location(
    "evaluate_scoring_agent",
    ROOT / "scripts" / "evaluation" / "scoring" / "evaluate_scoring_agent.py",
)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
compute_metrics = _mod.compute_metrics

_bundle_spec = importlib.util.spec_from_file_location(
    "build_scoring_107_bundle",
    ROOT / "scripts" / "tools" / "build_scoring_107_bundle.py",
)
_bundle_mod = importlib.util.module_from_spec(_bundle_spec)
assert _bundle_spec.loader is not None
_bundle_spec.loader.exec_module(_bundle_mod)
_build_gt_union = _bundle_mod._build_gt_union
_build_manifest_union = _bundle_mod._build_manifest_union
_domain_top = _bundle_mod._domain_top
_gt2_pdf_map = _bundle_mod._gt2_pdf_map
_pdf_for_pair = _bundle_mod._pdf_for_pair


def _macro_domain(raw: str) -> str:
    top = _domain_top(raw or "")
    return "it" if top == "other" else top


def _apply_macro_domain(per_pair: list[dict], manifest: dict[str, dict]) -> None:
    for r in per_pair:
        raw = (r.get("domain") or manifest.get(r["pair_id"], {}).get("domain") or "").strip()
        r["_domain"] = _macro_domain(raw)


def _metrics_ready_rows(per_pair: list[dict]) -> list[dict]:
    """
    compute_metrics() expects successful rows to have error=None.
    The consolidated 107 files store signed numeric error instead.
    """
    rows = _deep_copy_eval(per_pair)
    for r in rows:
        if r.get("pred_overall") is not None:
            r["error"] = None
    return rows


def _deep_copy_eval(data: dict) -> dict:
    return json.loads(json.dumps(data))


def _consistency_summary(cons: dict) -> dict:
    if not cons:
        return {}
    stds = [float(v["std"]) for v in cons.values() if isinstance(v, dict) and "std" in v]
    ranges = [float(v["range"]) for v in cons.values() if isinstance(v, dict) and "range" in v]
    return {
        "n_pairs": len(cons),
        "mean_std_overall_score": round(statistics.mean(stds), 4) if stds else 0.0,
        "median_std": round(statistics.median(stds), 4) if stds else 0.0,
        "max_std": round(max(stds), 4) if stds else 0.0,
        "mean_range": round(statistics.mean(ranges), 4) if ranges else 0.0,
    }


def _verify_gt_coverage(per_pair: list[dict], gt: dict[str, dict]) -> None:
    missing = [p["pair_id"] for p in per_pair if p["pair_id"] not in gt]
    if missing:
        raise SystemExit(f"GT missing for {len(missing)} pairs, e.g. {missing[:5]}")


def _build_manifest_rows(
    per_pair: list[dict],
    gt: dict[str, dict],
    manifest: dict[str, dict],
    gt2_pdf: dict[str, str],
) -> list[dict]:
    rows_out: list[dict] = []
    for r in per_pair:
        pid = r["pair_id"]
        man = manifest.get(pid, {})
        g = gt.get(pid, {})
        pdf = (r.get("mapped_pdf_path") or "").strip() or _pdf_for_pair(pid, r, gt2_pdf)
        raw_dom = (r.get("domain") or man.get("domain") or "").strip()
        sec = g.get("section_scores") or g.get("scores") or {}
        rows_out.append(
            {
                "pair_id": pid,
                "resume_pdf_path": pdf,
                "has_benchmark_pdf": bool(pdf.strip()),
                "jd_text": man.get("jd_text") or "",
                "jd_role": r.get("jd_role") or g.get("jd_role") or man.get("role_title"),
                "domain_sub": raw_dom,
                "domain_macro": _macro_domain(raw_dom),
                "benchmark_weights": man.get("weights") or g.get("weights"),
                "pair_type": r.get("_pair_type"),
                "source_subset": "hr_refined_40" if str(pid).startswith("gt2_") else "original_67",
                "gt": {
                    "overall": g.get("overall"),
                    "fit_level": g.get("fit_level"),
                    "section_scores": sec,
                    "university_tier": g.get("university_tier"),
                },
            }
        )
    return rows_out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gt = _build_gt_union()
    manifest = _build_manifest_union()
    gt2_pdf = _gt2_pdf_map()

    few_src = FEW_107 if FEW_107.exists() else FEW_ACTIVE
    zero_src = ZERO_107 if ZERO_107.exists() else ZERO_ACTIVE

    few = _deep_copy_eval(json.loads(few_src.read_text(encoding="utf-8")))
    zero = _deep_copy_eval(json.loads(zero_src.read_text(encoding="utf-8")))

    for label, ev in ("few", few), ("zero", zero):
        pp = ev.get("per_pair", [])
        _verify_gt_coverage(pp, gt)
        _apply_macro_domain(pp, manifest)
        ev["metrics"] = compute_metrics(_metrics_ready_rows(pp), gt)
        ev["run_info"] = dict(ev.get("run_info", {}))
        ev["run_info"]["domain_grouping"] = "hr_it_finance"

    cons_block: dict = {}
    cons_path = CONSISTENCY_JSON if CONSISTENCY_JSON.exists() else CONSISTENCY_ACTIVE
    if cons_path.exists():
        cons_raw = json.loads(cons_path.read_text(encoding="utf-8"))
        cons_block = dict(cons_raw.get("consistency") or {})
    few["consistency"] = cons_block

    bundle = {
        "meta": {
            "description": "Reference bundle for thesis-style scoring report (107 pairs).",
            "n_scoring_pairs": len(few["per_pair"]),
            "composition": "107 pairs; ground truth from HR expert annotation / validation.",
            "consistency_note": (
                "consistency block is from a separate 10-pair run (3 repeats each); "
                "do not mix its headline MAE with the 107-pair MAE."
            ),
        },
        "few": few,
        "zero": zero,
        "consistency": cons_block,
        "consistency_summary": _consistency_summary(cons_block),
    }
    BUNDLE_OUT.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest_rows = _build_manifest_rows(few["per_pair"], gt, manifest, gt2_pdf)
    MANIFEST_OUT.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n",
        encoding="utf-8",
    )

    # Domain counts (macro) must sum to 107
    from collections import Counter

    c = Counter(r["domain_macro"] for r in manifest_rows)
    print("Macro domain counts:", dict(c), "sum", sum(c.values()))

    print("Wrote", BUNDLE_OUT)
    print("Wrote", MANIFEST_OUT)


if __name__ == "__main__":
    main()
