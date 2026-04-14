"""
Ground Truth Pair Selector

Selects JD × Resume pairs for scoring agent ground truth.
Embeds hand-assigned weights (no LLM calls needed).

Pairing strategy:
  Finance resumes  × Finance JDs (matched) + HR JD (mismatched)
  HR resumes       × HR JDs (matched) + Finance JD (mismatched)
  IT resumes       × Python JDs (matched) + HR JD (mismatched)

Weight assignment rationale (sum = 10.0):
  Finance senior   : experience-heavy (4.5), skills mid (2.5)
  Finance entry    : education-heavy (3.0), experience lighter (3.0)
  HR               : experience (4.0), skills (2.5), education (2.0)
  IT senior        : skills-heavy (4.0), experience (4.0)
  IT entry         : skills (3.5), education (2.5)
  Mismatched JD    : generic balanced weights

Output:
    data/ground_truth/scoring/pairs_manifest.jsonl   — all pairs with weights + jd_text
    data/ground_truth/scoring/jds_selected.jsonl     — just the JDs used

Usage:
    python scripts/tools/select_gt_pairs.py

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
from pathlib import Path

BASE_DIR      = Path(__file__).resolve().parents[2]
JD_PATH       = BASE_DIR / "data" / "datasets" / "job_descriptions" / "all_jds.jsonl"
RESUME_PATH   = BASE_DIR / "data" / "ground_truth" / "scoring" / "resumes_annotated.jsonl"
OUT_PAIRS     = BASE_DIR / "data" / "ground_truth" / "scoring" / "pairs_manifest.jsonl"
OUT_JDS       = BASE_DIR / "data" / "ground_truth" / "scoring" / "jds_selected.jsonl"


# ── Hand-assigned weights (sum = 10.0) ────────────────────────────────────────
# Format: {basic_info, skills, experience, education, self_evaluation}

WEIGHTS = {
    # Finance
    "finance_senior": {
        "basic_info": 1.0, "skills": 2.5, "experience": 4.5,
        "education": 1.5, "self_evaluation": 0.5
    },
    "finance_entry": {
        "basic_info": 1.0, "skills": 2.5, "experience": 3.0,
        "education": 3.0, "self_evaluation": 0.5
    },
    # HR
    "hr_mid": {
        "basic_info": 1.0, "skills": 2.5, "experience": 4.0,
        "education": 2.0, "self_evaluation": 0.5
    },
    "hr_entry": {
        "basic_info": 1.0, "skills": 2.5, "experience": 3.0,
        "education": 3.0, "self_evaluation": 0.5
    },
    # IT / Python
    "it_senior": {
        "basic_info": 0.5, "skills": 4.0, "experience": 4.0,
        "education": 1.0, "self_evaluation": 0.5
    },
    "it_entry": {
        "basic_info": 0.5, "skills": 3.5, "experience": 3.0,
        "education": 2.5, "self_evaluation": 0.5
    },
    # Mismatched JD — generic balanced
    "mismatched": {
        "basic_info": 1.0, "skills": 3.0, "experience": 3.5,
        "education": 2.0, "self_evaluation": 0.5
    },
}

# ── JD selection ──────────────────────────────────────────────────────────────
# Each entry: (jd_id, weight_key, pair_type_label)

# Finance resumes use:
#   matched   → jd_031 Staff Accountant (entry), jd_032 Senior Financial Analyst (mid)
#   mismatched → jd_027 HR Generalist
FINANCE_JDS = [
    ("jd_031", "finance_entry",  "matched"),
    ("jd_032", "finance_senior", "matched"),
    ("jd_027", "mismatched",     "mismatched"),
]

# HR resumes use:
#   matched   → jd_023 Entry HR Coordinator, jd_025 HR Business Partner (mid)
#   mismatched → jd_030 Entry Financial Analyst
HR_JDS = [
    ("jd_023", "hr_entry", "matched"),
    ("jd_025", "hr_mid",   "matched"),
    ("jd_030", "mismatched", "mismatched"),
]

# IT resumes use:
#   matched   → jd_008 Junior Python Developer (entry), jd_010 Python Backend Engineer (mid)
#   mismatched → jd_023 Entry HR Coordinator
IT_JDS = [
    ("jd_008", "it_entry",  "matched"),
    ("jd_010", "it_senior", "matched"),
    ("jd_023", "mismatched", "mismatched"),
]

DOMAIN_JD_MAP = {
    "Finance CVs": FINANCE_JDS,
    "HR CVs":      HR_JDS,
    "it":          IT_JDS,
}


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    if not RESUME_PATH.exists():
        print(f"ERROR: {RESUME_PATH} not found.")
        print("Run scripts/tools/excel_to_jsonl.py first.")
        return

    # Load all JDs into a lookup dict
    jd_lookup: dict[str, dict] = {}
    with open(JD_PATH, encoding="utf-8") as f:
        for line in f:
            jd = json.loads(line.strip())
            jd_lookup[jd["jd_id"]] = jd

    # Load all resumes
    resumes = load_jsonl(RESUME_PATH)
    resume_lookup = {r["resume_id"]: r for r in resumes}

    pairs = []
    jds_used: dict[str, dict] = {}
    pair_id = 0

    for resume in resumes:
        domain = resume["domain"]
        jd_list = DOMAIN_JD_MAP.get(domain)
        if not jd_list:
            print(f"  SKIP: no JD mapping for domain '{domain}'")
            continue

        for jd_id, weight_key, pair_type in jd_list:
            jd = jd_lookup.get(jd_id)
            if not jd:
                print(f"  SKIP: JD {jd_id} not found")
                continue

            pair_id += 1
            pair = {
                "pair_id":    f"gt_{pair_id:03d}",
                "resume_id":  resume["resume_id"],
                "jd_id":      jd_id,
                "pair_type":  pair_type,   # "matched" | "mismatched"
                "jd_role":    jd["role_title"],
                "jd_domain":  jd["domain"],
                "jd_seniority": jd["seniority"],
                "resume_domain": domain,
                "resume_role":   resume["role"],
                "candidate_name": resume["basic_info"]["name"],
                "weights":    WEIGHTS[weight_key],
                "jd_text":    jd["jd_text"],
                "resume":     resume,       # full resume inline for Claude prompt
            }
            pairs.append(pair)
            jds_used[jd_id] = jd

    # Write pairs manifest
    OUT_PAIRS.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PAIRS, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # Write selected JDs
    with open(OUT_JDS, "w", encoding="utf-8") as f:
        for jd in jds_used.values():
            f.write(json.dumps(jd, ensure_ascii=False) + "\n")

    # Summary
    print(f"\nPairs manifest: {OUT_PAIRS}")
    print(f"Total pairs:    {len(pairs)}")
    print(f"JDs used:       {len(jds_used)}")
    print()

    from collections import Counter
    type_counts = Counter(p["pair_type"] for p in pairs)
    domain_counts = Counter(p["resume_domain"] for p in pairs)
    jd_counts = Counter(p["jd_id"] for p in pairs)

    print("By pair type:")
    for k, v in type_counts.items():
        print(f"  {k}: {v}")

    print("\nBy resume domain:")
    for k, v in domain_counts.items():
        print(f"  {k}: {v}")

    print("\nJDs used:")
    for jd_id, count in sorted(jd_counts.items()):
        jd = jd_lookup[jd_id]
        print(f"  {jd_id} ({jd['role_title']}): {count} pairs")

    print(f"\nWeights verify (all should sum to 10.0):")
    for key, w in WEIGHTS.items():
        total = sum(w.values())
        print(f"  {key}: {total:.1f} {'OK' if abs(total - 10.0) < 0.01 else 'ERROR'}")


if __name__ == "__main__":
    main()
