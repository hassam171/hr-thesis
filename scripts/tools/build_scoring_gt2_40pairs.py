from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

ANNOTATED_CSV = ROOT / "data" / "ground_truth" / "scoring" / "missing_30_candidate_paths_template.csv"
EXTRACT_GT = ROOT / "data" / "ground_truth" / "resume_extraction" / "ground_truth.jsonl"
SCORING_INPUT = ROOT / "data" / "ground_truth" / "scoring" / "input.jsonl"

OUT_RESUME = ROOT / "data" / "ground_truth" / "resume_extraction" / "scoring_gt2_resume_sections_40pairs.jsonl"
OUT_INPUT = ROOT / "data" / "ground_truth" / "scoring" / "input_gt2_40pairs.jsonl"
OUT_PLAN = ROOT / "data" / "ground_truth" / "scoring" / "input_gt2_40pairs_plan.json"


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def sections_to_text(sections: dict) -> str:
    parts: list[str] = []
    bi = sections.get("basic_info") or {}
    name = str(bi.get("name", "")).strip()
    email = str(bi.get("email", "")).strip()
    phone = str(bi.get("phone", "")).strip()
    linkedin = str(bi.get("linkedin", "")).strip()
    header = name
    contacts = " | ".join([x for x in [email, phone, linkedin] if x])
    if contacts:
        header = f"{header}\n{contacts}" if header else contacts
    if header:
        parts.append(header)

    parts.append("\nEDUCATION")
    edu = sections.get("education") or {}
    for d in edu.get("degrees") or []:
        degree = str(d.get("title") or d.get("degree") or "").strip()
        field = str(d.get("field", "")).strip()
        inst = str(d.get("institution", "")).strip()
        year = str(d.get("end_year") or d.get("year") or "").strip()
        line = " ".join(x for x in [degree, field] if x).strip()
        if inst:
            line = f"{line} — {inst}" if line else inst
        if year:
            line = f"{line} ({year})" if line else year
        if line:
            parts.append(f"  {line}")

    parts.append("\nEXPERIENCE")
    exp = sections.get("experience") or {}
    for j in exp.get("jobs") or []:
        title = str(j.get("title", "")).strip()
        company = str(j.get("company", "")).strip()
        start = str(j.get("start", "")).strip()
        end = str(j.get("end", "")).strip()
        period = " - ".join([x for x in [start, end] if x])
        line = f"{title} — {company}".strip(" —")
        if period:
            line = f"{line} ({period})"
        if line:
            parts.append(f"  {line}")
    for p in exp.get("projects") or []:
        pname = str(p.get("name", "")).strip()
        if pname:
            parts.append(f"  Project: {pname}")

    parts.append("\nSKILLS")
    sk = sections.get("skills") or {}
    for key in ("technical", "tools", "soft", "languages"):
        vals = sk.get(key) or []
        if vals:
            parts.append(f"  {key}: {', '.join(str(v) for v in vals if str(v).strip())}")

    parts.append("\nSELF EVALUATION")
    se = sections.get("self_evaluation") or {}
    text = str(se.get("text", "")).strip()
    if text:
        parts.append(f"  {text}")

    return "\n".join(parts).strip()


def main() -> None:
    # Existing JD/weights pool
    input_rows = load_jsonl(SCORING_INPUT)
    jd_by_role: dict[str, dict] = {}
    for r in input_rows:
        role = str(r.get("role_title", "")).strip()
        if role and role not in jd_by_role:
            jd_by_role[role] = {
                "role_title": role,
                "jd_text": r.get("jd_text", ""),
                "weights": r.get("weights", {}),
                "domain": r.get("domain", ""),
            }

    # Extraction GT by integer id
    ext_rows = load_jsonl(EXTRACT_GT)
    ext_by_id = {int(r["id"]): r for r in ext_rows if str(r.get("id", "")).isdigit()}

    # Annotated 30 CSV
    candidates: list[dict] = []
    with ANNOTATED_CSV.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            raw_id = str(row.get("id", "")).strip()
            if not raw_id.isdigit():
                continue
            rid = int(raw_id)
            if rid not in ext_by_id:
                continue
            candidates.append(
                {
                    "source_id": rid,
                    "candidate_name": str(row.get("candidate_name", "")).strip() or str(
                        (ext_by_id[rid].get("basic_info") or {}).get("name", "")
                    ).strip(),
                    "domain_raw": str(row.get("domain", "")).strip(),
                    "manual_pdf_path": str(row.get("manual_pdf_path", "")).strip(),
                    "sections": {
                        "basic_info": ext_by_id[rid].get("basic_info", {}) or {},
                        "education": ext_by_id[rid].get("education", {}) or {},
                        "experience": ext_by_id[rid].get("experience", {}) or {},
                        "skills": ext_by_id[rid].get("skills", {}) or {},
                        "self_evaluation": ext_by_id[rid].get("self_evaluation", {}) or {},
                    },
                }
            )

    # 30 matched-seniority mapping rules
    def matched_role(c: dict) -> str:
        sid = c["source_id"]
        d = c["domain_raw"].lower()
        p = c["manual_pdf_path"].lower()
        if "finance" in d:
            if sid in {2, 5, 6}:
                return "Accounting Manager"  # assistant manager finance cluster
            return "Staff Accountant"
        if "hr" in d:
            if "hr officer" in p:
                return "Junior Talent Acquisition Coordinator"
            if "assistant manager hr" in p:
                return "Technical Recruiter"
            if "manager hr" in p:
                return "HR Manager - Mid Level"
            return "Technical Recruiter"
        if d == "it":
            if "junior software developer" in p:
                return "Junior Python Developer"
            return "Python Developer - Mid Level"
        return "Junior Python Developer"

    matched_30 = []
    for c in candidates:
        role = matched_role(c)
        if role not in jd_by_role:
            raise ValueError(f"Role not found in scoring input pool: {role}")
        matched_30.append((c, role, "matched_seniority"))

    # 10 cross-seniority (domain-relevant but intentionally mismatched seniority)
    by_id = {c["source_id"]: c for c in candidates}
    cross_plan = [
        (2, "Junior Finance Analyst"),
        (5, "Junior Finance Analyst"),
        (25, "HR Manager - Mid Level"),
        (26, "HR Manager - Mid Level"),
        (27, "HR Manager - Mid Level"),
        (28, "Junior Talent Acquisition Coordinator"),
        (29, "Junior Talent Acquisition Coordinator"),
        (41, "Python Developer - Mid Level"),
        (42, "Python Developer - Mid Level"),
        (43, "Python Developer - Mid Level"),
    ]
    cross_10 = []
    for sid, role in cross_plan:
        c = by_id.get(sid)
        if not c:
            continue
        if role not in jd_by_role:
            raise ValueError(f"Cross-seniority role not found: {role}")
        cross_10.append((c, role, "cross_seniority"))

    all_pairs = matched_30 + cross_10
    if len(all_pairs) != 40:
        raise ValueError(f"Expected 40 pairs, got {len(all_pairs)}")

    resume_out_rows: list[dict] = []
    input_out_rows: list[dict] = []
    dom_counter = Counter()
    split_counter = Counter()

    for i, (cand, role, split) in enumerate(all_pairs, start=1):
        pid = f"gt2_{i:03d}"
        dom_raw = cand["domain_raw"]
        dom_norm = "finance" if "finance" in dom_raw.lower() else "hr" if "hr" in dom_raw.lower() else "it"

        sections = cand["sections"] or {}
        resume_out_rows.append(
            {
                "id": pid,
                "source_resume_id": cand["source_id"],
                "candidate_name": cand["candidate_name"],
                "domain": dom_norm,
                "pair_type": split,
                "manual_pdf_path": cand["manual_pdf_path"],
                "sections": sections,
            }
        )

        jd = jd_by_role[role]
        input_out_rows.append(
            {
                "id": pid,
                "domain": dom_norm,
                "role_title": role,
                "weights": jd["weights"],
                "jd_text": jd["jd_text"],
                "resume_text": sections_to_text(sections),
                "pair_type": split,
                "source_resume_id": cand["source_id"],
                "candidate_name": cand["candidate_name"],
            }
        )

        dom_counter[dom_norm] += 1
        split_counter[split] += 1

    OUT_RESUME.parent.mkdir(parents=True, exist_ok=True)
    OUT_INPUT.parent.mkdir(parents=True, exist_ok=True)
    OUT_PLAN.parent.mkdir(parents=True, exist_ok=True)

    with OUT_RESUME.open("w", encoding="utf-8") as f:
        for r in resume_out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with OUT_INPUT.open("w", encoding="utf-8") as f:
        for r in input_out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    plan = {
        "total_pairs": len(all_pairs),
        "split_counts": dict(split_counter),
        "domain_counts_it_hr_finance": dict(dom_counter),
        "out_resume_jsonl": str(OUT_RESUME),
        "out_scoring_input_jsonl": str(OUT_INPUT),
    }
    OUT_PLAN.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()

