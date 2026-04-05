"""
Build the 60-resume annotation list (run once before annotating).

Selects a stratified sample of 60 resumes across all domains and roles,
saves the list to data/ground_truth/resume_extraction/resume_list.json.

Selection is seeded (random.seed(42)) so it is reproducible — running
this twice always produces the same list.

Usage:
    python scripts/tools/build_resume_list.py

Author: Hassam Kafeel
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

BASE_DIR    = Path(__file__).resolve().parents[2]
RESUMES_DIR = BASE_DIR / "data" / "datasets" / "resumes"
GT_DIR      = BASE_DIR / "data" / "ground_truth" / "resume_extraction"
LIST_PATH   = GT_DIR / "resume_list.json"

# Stratified target counts — 20 per domain, 60 total
TARGETS = {
    ("Finance CVs", "Assistant manager finance"): 7,
    ("Finance CVs", "Finance Specialist"):        7,
    ("Finance CVs", "Finance officer"):           6,
    ("HR CVs",      "HR Officer"):                7,
    ("HR CVs",      "Manager HR"):                7,
    ("HR CVs",      "Assistant Manager HR"):      6,
    ("it",          "Junior software developer"): 5,
    ("it",          "python it"):                 5,
    ("it",          "mern it"):                   4,
    ("it",          "computer vision"):           3,
    ("it",          "Senior program Manager"):    3,
}

def main() -> None:
    random.seed(42)  # reproducible selection

    # Group all PDFs by (domain_folder, role_folder)
    from collections import defaultdict
    groups: dict[tuple, list[Path]] = defaultdict(list)
    for pdf in RESUMES_DIR.rglob("*.pdf"):
        role_folder   = pdf.parent.name
        domain_folder = pdf.parent.parent.name
        groups[(domain_folder, role_folder)].append(pdf)

    selected: list[dict] = []
    resume_id = 1
    missing   = []

    for (domain, role), count in TARGETS.items():
        pool   = sorted(groups.get((domain, role), []))
        picked = random.sample(pool, min(count, len(pool)))
        if len(picked) < count:
            missing.append(f"  {domain}/{role}: wanted {count}, only {len(picked)} available")

        for p in sorted(picked):
            selected.append({
                "id":        resume_id,
                "domain":    domain,
                "role":      role,
                "file_path": str(p),
                "file_name": p.name,
            })
            resume_id += 1

    GT_DIR.mkdir(parents=True, exist_ok=True)
    LIST_PATH.write_text(
        json.dumps(selected, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nResume list built: {len(selected)} resumes")
    print(f"Saved: {LIST_PATH}")

    if missing:
        print("\nWarnings (fewer available than targeted):")
        for m in missing:
            print(m)

    print("\nBreakdown:")
    for (domain, role), count in TARGETS.items():
        actual = sum(1 for e in selected if e["domain"] == domain and e["role"] == role)
        print(f"  {domain:<20} {role:<30} {actual}/{count}")

    print(f"\nNext step:")
    print(f"  python scripts/tools/annotate_resumes.py")


if __name__ == "__main__":
    main()
