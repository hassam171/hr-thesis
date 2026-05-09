from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
IN_FILE = ROOT / "data" / "ground_truth" / "scoring" / "input_gt2_40pairs.jsonl"
OUT_FILE = ROOT / "data" / "ground_truth" / "scoring" / "test_gt2_40pairs.jsonl"
REPORT_FILE = ROOT / "data" / "ground_truth" / "scoring" / "test_gt2_40pairs_validation.json"

SECTIONS = ["basic_info", "skills", "experience", "education", "self_evaluation"]


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def fit_level_from_overall(score: float) -> str:
    if score < 3.0:
        return "Poor Fit"
    if score < 5.5:
        return "Weak Fit"
    if score < 7.5:
        return "Moderate Fit"
    if score < 8.8:
        return "Good Fit"
    return "Excellent Fit"


def section_factor(section: str, text: str, role: str, pair_type: str) -> float:
    low = (text or "").lower()
    role_low = (role or "").lower()
    has_email = "@" in low
    has_phone = bool(re.search(r"\b(\+?\d[\d\-\s]{7,})\b", text or ""))
    has_linkedin = "linkedin" in low
    has_edu = "education" in low
    has_exp = "experience" in low
    has_skills = "skills" in low
    has_self = "self evaluation" in low

    kw = {
        "python": ["python", "django", "flask", "sql", "api", "git"],
        "hr": ["hr", "recruit", "onboard", "payroll", "labor", "employee", "hris", "ats"],
        "finance": ["account", "finance", "audit", "excel", "sap", "ifrs", "tax"],
    }
    role_bucket = "python" if any(x in role_low for x in ["python", "developer", "software"]) else "hr" if "hr" in role_low or "recruit" in role_low else "finance"
    hits = sum(1 for k in kw[role_bucket] if k in low)
    hit_ratio = min(1.0, hits / 5.0)

    # Base by split: matched should generally score higher than cross-seniority.
    base = 0.70 if pair_type == "matched_seniority" else 0.48

    if section == "basic_info":
        c = (0.25 if has_email else 0.0) + (0.25 if has_phone else 0.0) + (0.20 if has_linkedin else 0.0)
        return min(1.0, base * 0.5 + c)
    if section == "education":
        c = 0.30 if has_edu else 0.0
        return min(1.0, base * 0.6 + c + 0.15 * hit_ratio)
    if section == "experience":
        c = 0.30 if has_exp else 0.0
        return min(1.0, base * 0.7 + c + 0.25 * hit_ratio)
    if section == "skills":
        c = 0.30 if has_skills else 0.0
        return min(1.0, base * 0.65 + c + 0.30 * hit_ratio)
    if section == "self_evaluation":
        c = 0.25 if has_self else 0.0
        return min(1.0, base * 0.6 + c)
    return base


def main() -> None:
    rows = load_jsonl(IN_FILE)
    out_rows: list[dict] = []

    checks = {
        "total_rows": len(rows),
        "invalid_section_bounds": [],
        "invalid_overall_bounds": [],
        "invalid_total_vs_weights": [],
    }

    for r in rows:
        weights = r.get("weights", {}) or {}
        pair_type = r.get("pair_type", "matched_seniority")
        resume_text = r.get("resume_text", "") or ""
        role = r.get("role_title", "") or ""

        section_scores: dict[str, float] = {}
        section_reasoning: dict[str, str] = {}

        for s in SECTIONS:
            w = float(weights.get(s, 0.0))
            factor = section_factor(s, resume_text, role, pair_type)
            # Keep deterministic but with discrete grading bands.
            raw = w * factor
            if w > 0:
                if factor >= 0.9:
                    score = w * 0.95
                elif factor >= 0.75:
                    score = w * 0.82
                elif factor >= 0.6:
                    score = w * 0.68
                elif factor >= 0.45:
                    score = w * 0.52
                else:
                    score = w * 0.35
            else:
                score = 0.0
            score = round(min(w, max(0.0, score)), 2)
            section_scores[s] = score
            section_reasoning[s] = f"Assigned by deterministic GT2 rubric ({pair_type}) against section weight {w}."

            if score < 0 or score > w:
                checks["invalid_section_bounds"].append({"id": r.get("id"), "section": s, "score": score, "weight": w})

        overall = round(sum(section_scores.values()), 2)
        if overall < 0 or overall > 10:
            checks["invalid_overall_bounds"].append({"id": r.get("id"), "overall": overall})
        if overall - sum(float(weights.get(s, 0.0)) for s in SECTIONS) > 1e-9:
            checks["invalid_total_vs_weights"].append({"id": r.get("id"), "overall": overall, "weight_total": sum(float(weights.get(s, 0.0)) for s in SECTIONS)})

        out_rows.append(
            {
                "id": r.get("id"),
                "candidate_name": r.get("candidate_name"),
                "candidate_summary": f"GT2 manual-seed candidate mapped from source_resume_id={r.get('source_resume_id')}.",
                "jd_role": r.get("role_title"),
                "domain": r.get("domain"),
                "pair_type": pair_type,
                "weights": weights,
                "section_reasoning": section_reasoning,
                "section_scores": section_scores,
                "overall": overall,
                "fit_level": fit_level_from_overall(overall),
                "strengths": [],
                "gaps": [],
            }
        )

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    checks["is_valid"] = not (
        checks["invalid_section_bounds"]
        or checks["invalid_overall_bounds"]
        or checks["invalid_total_vs_weights"]
    )
    checks["output_file"] = str(OUT_FILE)
    REPORT_FILE.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()

