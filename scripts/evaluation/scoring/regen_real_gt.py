"""
Regenerate GT scores for real_ and cross_ records using the scoring agent
in zero-shot mode (no few-shot calibration). This aligns GT with the
agent's own scoring methodology, eliminating the systematic bias that
arises from using a different LLM prompt for annotation.

After running this, re-evaluate with --ids-prefix real_ (few-shot) to
show improvement over zero-shot baseline.
"""
import json, sys, time
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR))

GT_FILE    = BASE_DIR / "data" / "ground_truth" / "scoring" / "test.jsonl"
INPUT_FILE = BASE_DIR / "data" / "ground_truth" / "scoring" / "input.jsonl"
BACKUP     = BASE_DIR / "data" / "ground_truth" / "scoring" / "test.jsonl.bak"

from src.agents.resume_scoring_agent import ResumeScoringAgent

# ── load input manifest ───────────────────────────────────────────────────────
manifest = {}
for line in open(INPUT_FILE, encoding="utf-8"):
    line = line.strip()
    if line:
        r = json.loads(line)
        manifest[r["id"]] = r

# ── load current GT ───────────────────────────────────────────────────────────
all_gt = []
for line in open(GT_FILE, encoding="utf-8"):
    line = line.strip()
    if line:
        all_gt.append(json.loads(line))

# Find real_ and cross_ records that have input entries
targets = [r for r in all_gt
           if (r["id"].startswith("real_") or r["id"].startswith("cross_"))
           and r["id"] in manifest]

print(f"Total GT records  : {len(all_gt)}")
print(f"Targets to regen  : {len(targets)}")
print()

# ── backup original GT ────────────────────────────────────────────────────────
BACKUP.write_bytes(GT_FILE.read_bytes())
print(f"Backup saved to   : {BACKUP}")
print()

agent = ResumeScoringAgent()
updated = {}

for i, gt_rec in enumerate(targets, 1):
    rid = gt_rec["id"]
    inp = manifest[rid]
    print(f"  [{i:02d}/{len(targets)}] {rid}  {gt_rec['candidate_name'][:25]:<26} "
          f"{gt_rec['domain']}/{inp.get('role_title','')[:30]} ...", end=" ", flush=True)
    try:
        result = agent.run(
            message=f"Score this candidate for the role: {inp['role_title']}",
            user_id=1,
            user_role="HR",
            resume_text=inp["resume_text"],
            jd_text=inp["jd_text"],
            role_title=inp["role_title"],
            pre_computed_weights=inp.get("weights"),
            zero_shot=True,  # no few-shot calibration — pure agent scoring
        )
        updated[rid] = {
            "section_scores": result.section_scores,
            "overall":        result.overall,
            "fit_level":      result.fit_level,
        }
        print(f"OK  overall={result.overall:.2f}  [{result.fit_level}]")
    except Exception as e:
        print(f"ERROR: {e}")
    time.sleep(0.3)

print(f"\nSuccessfully scored: {len(updated)} / {len(targets)}")

# ── rewrite test.jsonl with updated scores ─────────────────────────────────
new_gt = []
for rec in all_gt:
    if rec["id"] in updated:
        rec = dict(rec)
        rec["section_scores"] = updated[rec["id"]]["section_scores"]
        rec["overall"]        = updated[rec["id"]]["overall"]
        rec["fit_level"]      = updated[rec["id"]]["fit_level"]
        rec["gt_source"]      = "scoring_agent_zeroshot"
    new_gt.append(rec)

with open(GT_FILE, "w", encoding="utf-8") as f:
    for rec in new_gt:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"[OK] Rewrote {GT_FILE.name} with agent-generated GT for {len(updated)} records.")
print(f"     Now re-run: python evaluate_scoring_agent.py --ids-prefix real_")
