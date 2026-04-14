"""
Scoring Prompt Batch Builder

Reads pairs_manifest.jsonl and produces ready-to-paste batch files
for the Claude annotator session.

Each batch file = formatted text with all pair data embedded,
ready to paste after the system prompt in docs/prompts/scoring_annotator_prompt.md

Output:
    data/ground_truth/scoring/batches/batch_01_finance.txt
    data/ground_truth/scoring/batches/batch_02_hr.txt
    data/ground_truth/scoring/batches/batch_03_it.txt

Usage:
    python scripts/tools/build_scoring_prompt_batches.py

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

from __future__ import annotations

import json
from pathlib import Path

BASE_DIR   = Path(__file__).resolve().parents[2]
PAIRS_PATH = BASE_DIR / "data" / "ground_truth" / "scoring" / "pairs_manifest.jsonl"
BATCH_DIR  = BASE_DIR / "data" / "ground_truth" / "scoring" / "batches"


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def format_resume(r: dict) -> str:
    """Format a resume dict into readable text for Claude."""
    lines = []

    bi = r.get("basic_info", {})
    lines.append(f"Name: {bi.get('name', '')}")
    lines.append(f"Email: {bi.get('email', '')}")
    lines.append(f"Phone: {bi.get('phone', '')}")
    lines.append(f"Location: {bi.get('location', '')}")
    if bi.get("linkedin"):
        lines.append(f"LinkedIn: {bi['linkedin']}")
    if bi.get("github"):
        lines.append(f"GitHub: {bi['github']}")
    if bi.get("portfolio"):
        lines.append(f"Portfolio: {bi['portfolio']}")

    edu = r.get("education", {})
    lines.append("\nEDUCATION:")
    if edu.get("degrees"):
        lines.append(f"  Degrees: {edu['degrees']}")
    if edu.get("certifications"):
        lines.append(f"  Certifications: {edu['certifications']}")
    if edu.get("courses"):
        lines.append(f"  Courses: {edu['courses']}")
    if edu.get("publications"):
        lines.append(f"  Publications: {edu['publications']}")

    exp = r.get("experience", {})
    lines.append("\nEXPERIENCE:")
    if exp.get("jobs"):
        lines.append(f"  Jobs: {exp['jobs'][:800]}")  # truncate very long job descriptions
    if exp.get("projects"):
        lines.append(f"  Projects: {exp['projects'][:400]}")

    sk = r.get("skills", {})
    lines.append("\nSKILLS:")
    if sk.get("technical"):
        lines.append(f"  Technical: {sk['technical']}")
    if sk.get("tools"):
        lines.append(f"  Tools: {sk['tools']}")
    if sk.get("soft"):
        lines.append(f"  Soft: {sk['soft']}")
    if sk.get("languages"):
        lines.append(f"  Languages: {sk['languages']}")

    se = r.get("self_evaluation", {})
    if se.get("text"):
        lines.append(f"\nSELF EVALUATION ({se.get('heading', 'Objective')}):")
        lines.append(f"  {se['text'][:400]}")

    if r.get("expected_flags"):
        lines.append(f"\nFLAGS (annotator notes): {r['expected_flags']}")

    return "\n".join(lines)


def format_pair(pair: dict, index: int) -> str:
    """Format one pair as the Claude input block."""
    weights = pair["weights"]
    resume = pair["resume"]

    lines = [
        f"{'='*70}",
        f"PAIR {index}: {pair['pair_id']}",
        f"Resume ID: {pair['resume_id']} | Candidate: {pair['candidate_name']}",
        f"Resume domain: {pair['resume_domain']} | Role applied: {pair['resume_role']}",
        f"JD: {pair['jd_id']} — {pair['jd_role']} ({pair['jd_seniority']})",
        f"Pair type: {pair['pair_type'].upper()}",
        f"",
        f"WEIGHTS (score each section out of its weight, total = 10.0):",
        f"  basic_info:      out of {weights['basic_info']}",
        f"  education:       out of {weights['education']}",
        f"  experience:      out of {weights['experience']}",
        f"  skills:          out of {weights['skills']}",
        f"  self_evaluation: out of {weights['self_evaluation']}",
        f"",
        f"JOB DESCRIPTION:",
        f"{pair['jd_text']}",
        f"",
        f"RESUME:",
        format_resume(resume),
        f"",
        f"Score this pair as JSON (pair_id: \"{pair['pair_id']}\", resume_id: \"{pair['resume_id']}\", jd_id: \"{pair['jd_id']}\"):",
        f"",
    ]
    return "\n".join(lines)


def build_batches() -> None:
    if not PAIRS_PATH.exists():
        print(f"ERROR: {PAIRS_PATH} not found.")
        print("Run scripts/tools/select_gt_pairs.py first.")
        return

    pairs = load_jsonl(PAIRS_PATH)
    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    # Group by domain
    batches = {
        "Finance CVs": [],
        "HR CVs": [],
        "it": [],
    }
    for pair in pairs:
        domain = pair["resume_domain"]
        if domain in batches:
            batches[domain].append(pair)

    batch_files = {
        "Finance CVs": BATCH_DIR / "batch_01_finance.txt",
        "HR CVs":      BATCH_DIR / "batch_02_hr.txt",
        "it":          BATCH_DIR / "batch_03_it.txt",
    }

    for domain, domain_pairs in batches.items():
        out_path = batch_files[domain]
        lines = [
            f"Score the following {len(domain_pairs)} resume-JD pairs.",
            f"Domain: {domain}",
            f"Return one JSON object per line for each pair_id.",
            f"",
        ]
        for i, pair in enumerate(domain_pairs, 1):
            lines.append(format_pair(pair, i))

        lines.append("="*70)
        lines.append(f"END OF BATCH — {len(domain_pairs)} pairs total.")
        lines.append("Return exactly one JSON object per line for each pair above.")

        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        # Estimate tokens (rough: 1 token ≈ 4 chars)
        content = "\n".join(lines)
        est_tokens = len(content) // 4
        print(f"  {out_path.name}: {len(domain_pairs)} pairs, ~{est_tokens:,} tokens input")

    print(f"\nBatches written to: {BATCH_DIR}")
    print(f"Total pairs: {len(pairs)}")
    print()
    print("NEXT STEPS:")
    print("  1. Open docs/prompts/scoring_annotator_prompt.md")
    print("  2. Start a fresh Claude session")
    print("  3. Paste the system prompt from that file")
    print("  4. Paste batch_01_finance.txt -> copy JSON output")
    print("  5. Paste batch_02_hr.txt -> copy JSON output")
    print("  6. Paste batch_03_it.txt -> copy JSON output")
    print("  7. Combine all JSON lines into:")
    print("     data/ground_truth/scoring/scoring_gt.jsonl")


if __name__ == "__main__":
    build_batches()
