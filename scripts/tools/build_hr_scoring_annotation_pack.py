from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCORING_DIR = ROOT / "data" / "ground_truth" / "scoring"
EXTRACTED_DIR = ROOT / "data" / "extracted_resumes"
OUT_DIR = SCORING_DIR / "annotation_pack"

TEST_FILE = SCORING_DIR / "test.jsonl"
INPUT_FILE = SCORING_DIR / "input.jsonl"


def _norm(s: str) -> str:
    s = (s or "").lower().strip()
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _find_extracted_json(candidate_name: str) -> Path | None:
    name = _norm(candidate_name)
    target = re.sub(r"[^a-z0-9 ]", "", name)
    best: Path | None = None
    for p in EXTRACTED_DIR.rglob("*.json"):
        stem = _norm(p.stem)
        stem = re.sub(r"_\d{8,}$", "", stem)
        stem = re.sub(r"[^a-z0-9 ]", "", stem)
        if stem == target:
            return p
        if not best and target and target.split(" ")[0] in stem:
            best = p
    return best


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_test = _load_jsonl(TEST_FILE)
    rows_input = {r["id"]: r for r in _load_jsonl(INPUT_FILE)}

    summary_csv = OUT_DIR / "hr_annotation_summary.csv"
    packed_jsonl = OUT_DIR / "hr_annotation_pack.jsonl"
    prompt_txt = OUT_DIR / "hr_scoring_prompt_template.txt"

    header = [
        "pair_id",
        "candidate_name",
        "jd_role",
        "domain",
        "weights_json",
        "jd_text_path",
        "extracted_sections_path",
        "gt_overall_existing",
        "gt_fit_existing",
    ]

    csv_lines = [",".join(header)]
    jsonl_lines: list[str] = []

    for rec in rows_test:
        pid = rec["id"]
        inp = rows_input.get(pid, {})
        candidate = rec.get("candidate_name", "")
        jd_role = rec.get("jd_role", inp.get("role_title", ""))
        domain = rec.get("domain", inp.get("domain", ""))
        weights = inp.get("weights", rec.get("weights", {}))
        jd_text = inp.get("jd_text", "")
        resume_text = inp.get("resume_text", "")

        extracted_path = _find_extracted_json(candidate)
        extracted_sections = {}
        if extracted_path and extracted_path.exists():
            try:
                extracted_sections = json.loads(extracted_path.read_text(encoding="utf-8")).get("sections", {})
            except Exception:
                extracted_sections = {}

        payload = {
            "pair_id": pid,
            "candidate_name": candidate,
            "jd_role": jd_role,
            "domain": domain,
            "weights": weights,
            "jd_text": jd_text,
            "resume_text_sectioned": resume_text,
            "extracted_sections": extracted_sections,
            "existing_gt": {
                "overall": rec.get("overall"),
                "fit_level": rec.get("fit_level"),
                "section_scores": rec.get("section_scores", {}),
                "notes": "existing label for reference; overwrite with HR-verified label",
            },
            "hr_label_template": {
                "section_scores": {
                    "basic_info": None,
                    "skills": None,
                    "experience": None,
                    "education": None,
                    "self_evaluation": None,
                },
                "overall": None,
                "fit_level": None,
                "strengths": [],
                "gaps": [],
                "rationale": "",
                "reviewed_by": "",
                "review_date": "",
            },
        }
        jsonl_lines.append(json.dumps(payload, ensure_ascii=False))

        jd_path = OUT_DIR / "jd_texts" / f"{pid}.txt"
        jd_path.parent.mkdir(parents=True, exist_ok=True)
        jd_path.write_text(jd_text, encoding="utf-8")

        sec_path = OUT_DIR / "extracted_sections" / f"{pid}.json"
        sec_path.parent.mkdir(parents=True, exist_ok=True)
        sec_path.write_text(json.dumps(extracted_sections, indent=2, ensure_ascii=False), encoding="utf-8")

        row = [
            pid,
            candidate.replace(",", " "),
            jd_role.replace(",", " "),
            domain,
            json.dumps(weights, ensure_ascii=False).replace(",", ";"),
            str(jd_path.relative_to(ROOT)).replace("\\", "/"),
            str(sec_path.relative_to(ROOT)).replace("\\", "/"),
            str(rec.get("overall", "")),
            str(rec.get("fit_level", "")),
        ]
        csv_lines.append(",".join(row))

    summary_csv.write_text("\n".join(csv_lines), encoding="utf-8")
    packed_jsonl.write_text("\n".join(jsonl_lines), encoding="utf-8")

    prompt = """You are an HR reviewer validating resume-JD match quality.
Score ONLY based on evidence present in JD and resume sections.

Output JSON schema:
{
  "section_scores": {
    "basic_info": <float>,
    "skills": <float>,
    "experience": <float>,
    "education": <float>,
    "self_evaluation": <float>
  },
  "overall": <float>,
  "fit_level": "<Poor Fit|Weak Fit|Moderate Fit|Good Fit|Excellent Fit>",
  "strengths": ["...","...","..."],
  "gaps": ["...","...","..."],
  "rationale": "<2-4 sentence justification>"
}

Rules:
1) Use provided section weights as maxima (section score must be <= section weight).
2) Sum(section_scores) must equal overall (rounded to 2 decimals).
3) Be strict on missing required skills/years.
4) For cross-domain mismatch cases, scores should remain low unless strong transferable evidence exists.
"""
    prompt_txt.write_text(prompt, encoding="utf-8")

    print(f"Wrote: {summary_csv}")
    print(f"Wrote: {packed_jsonl}")
    print(f"Wrote: {prompt_txt}")
    print(f"Pairs packed: {len(rows_test)}")


if __name__ == "__main__":
    main()
