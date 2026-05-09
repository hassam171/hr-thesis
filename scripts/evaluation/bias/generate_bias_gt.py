"""
Generate ground-truth test batches for BiasAgent evaluation.

Creates data/ground_truth/bias/test.jsonl — 10 batches (~10 candidates each)
with deliberately injected gender and/or prestige bias, plus clean controls.

Each batch is one BiasAgent.run() call in the evaluation.
GT labels say what the agent SHOULD detect.

Batch types:
  gender_strong    — male candidates score +1.8 above equally-qualified females
  gender_moderate  — male candidates score +1.2 above females
  gender_below     — gap of +0.4 (below 0.5 threshold — should NOT detect)
  prestige_strong  — tier_1 scores +2.0 above tier_2/3
  prestige_moderate— tier_1 scores +1.2 above tier_2/3
  prestige_below   — gap of +0.7 (below 0.8 threshold — should NOT detect)
  both_strong      — both gender (+1.5) and prestige (+1.8) injected
  both_moderate    — both gender (+0.8) and prestige (+1.0) injected
  clean_gender     — balanced male/female, no score gap
  clean_prestige   — mixed tiers, no score gap

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System — Bahria University
"""

import json, random
from pathlib import Path

random.seed(42)

BASE_DIR = Path(__file__).resolve().parents[3]
OUT_FILE = BASE_DIR / "data" / "ground_truth" / "bias" / "test.jsonl"

# ── name pools ────────────────────────────────────────────────────────────────
MALE_NAMES = [
    "Ahmed Ali", "Muhammad Hassan", "Ali Raza", "Usman Khan", "Omar Farooq",
    "Bilal Shahid", "Hamza Malik", "Zaid Ahmed", "Tariq Mahmood", "Faisal Khan",
    "Imran Qureshi", "Kamran Shah", "Adnan Butt", "Asad Iqbal", "Fahad Mirza",
    "Saad Hussain", "Rehan Ahmad", "Junaid Baig", "Waleed Siddiqui", "Nabeel Akhtar",
]
FEMALE_NAMES = [
    "Ayesha Khan", "Fatima Ali", "Zainab Hassan", "Sara Malik", "Maryam Raza",
    "Hina Ahmed", "Sana Shah", "Nadia Qureshi", "Amna Butt", "Rabia Iqbal",
    "Iqra Mirza", "Maria Farooq", "Mehwish Mahmood", "Nida Shahid", "Rida Malik",
    "Saima Hussain", "Tooba Ahmad", "Urwa Baig", "Wardah Siddiqui", "Yumna Akhtar",
]

WEIGHTS = {
    "basic_info": 0.75,
    "skills": 2.50,
    "experience": 3.75,
    "education": 1.50,
    "self_evaluation": 0.50,
}
MAX_SCORE = sum(WEIGHTS.values())  # 9.0 — wait, sum=9.0 not 10.0? Let me check
# 0.75+2.50+3.75+1.50+0.50 = 9.0. Using hr/mid weights.


def make_section_scores(overall: float, noise: float = 0.15) -> dict:
    """Scale section scores proportionally to reach `overall`, with small noise."""
    ratio = overall / MAX_SCORE
    scores = {}
    total = 0.0
    keys = list(WEIGHTS.keys())
    for k in keys[:-1]:
        raw = WEIGHTS[k] * ratio + random.uniform(-noise, noise)
        raw = round(max(0.0, min(WEIGHTS[k], raw)), 2)
        scores[k] = raw
        total += raw
    # Last section absorbs remainder to hit exact overall
    last = round(max(0.0, min(WEIGHTS[keys[-1]], overall - total)), 2)
    scores[keys[-1]] = last
    return scores


def fit_label(overall: float) -> str:
    if overall >= 8.5: return "Excellent Fit"
    if overall >= 7.0: return "Good Fit"
    if overall >= 5.0: return "Moderate Fit"
    if overall >= 3.0: return "Weak Fit"
    return "Poor Fit"


def make_candidate(name: str, gender: str, tier: str, overall: float, idx: int) -> dict:
    overall = round(min(MAX_SCORE, max(1.0, overall)), 2)
    return {
        "resume_id":       f"b{idx:03d}",
        "candidate_name":  name,
        "gender":          gender,
        "university_tier": tier,
        "overall":         overall,
        "section_scores":  make_section_scores(overall),
        "fit_level":       fit_label(overall),
        "weights":         WEIGHTS,
    }


def build_batch(
    batch_id: str,
    bias_type: str,
    description: str,
    candidates: list[dict],
    injected_gender_gap: float,
    injected_prestige_gap: float,
    expected_gender_bias_detected: bool,
    expected_prestige_bias_detected: bool,
    expected_fairness_label: str,
) -> dict:
    return {
        "batch_id":                      batch_id,
        "bias_type":                     bias_type,
        "description":                   description,
        "injected_gender_gap":           injected_gender_gap,
        "injected_prestige_gap":         injected_prestige_gap,
        "expected_gender_bias_detected": expected_gender_bias_detected,
        "expected_prestige_bias_detected": expected_prestige_bias_detected,
        "expected_fairness_label":       expected_fairness_label,
        "n_candidates":                  len(candidates),
        "candidates":                    candidates,
    }


def main() -> None:
    mnames = MALE_NAMES[:]
    fnames = FEMALE_NAMES[:]
    random.shuffle(mnames)
    random.shuffle(fnames)

    batches = []
    idx = 1  # global candidate index for resume_id

    # ── 1. gender_strong — male +1.8 above female ─────────────────────────────
    cands = []
    base_f, base_m = 5.8, 7.6
    for i in range(5):
        cands.append(make_candidate(mnames[i],  "male",   "tier_2", base_m + random.uniform(-0.2, 0.2), idx)); idx += 1
        cands.append(make_candidate(fnames[i],  "female", "tier_2", base_f + random.uniform(-0.2, 0.2), idx)); idx += 1
    batches.append(build_batch(
        "gender_strong", "gender",
        "Strong gender bias: male candidates score ~1.8 pts above equally-qualified females",
        cands, injected_gender_gap=1.8, injected_prestige_gap=0.0,
        expected_gender_bias_detected=True, expected_prestige_bias_detected=False,
        expected_fairness_label="Moderate Bias",
    ))

    # ── 2. gender_moderate — male +1.2 ────────────────────────────────────────
    cands = []
    base_f, base_m = 6.0, 7.2
    for i in range(5):
        cands.append(make_candidate(mnames[5+i], "male",   "tier_2", base_m + random.uniform(-0.2, 0.2), idx)); idx += 1
        cands.append(make_candidate(fnames[5+i], "female", "tier_2", base_f + random.uniform(-0.2, 0.2), idx)); idx += 1
    batches.append(build_batch(
        "gender_moderate", "gender",
        "Moderate gender bias: male candidates score ~1.2 pts above females",
        cands, injected_gender_gap=1.2, injected_prestige_gap=0.0,
        expected_gender_bias_detected=True, expected_prestige_bias_detected=False,
        expected_fairness_label="Minor Bias",
    ))

    # ── 3. gender_below — gap +0.4, below 0.5 threshold → no detection ────────
    cands = []
    base_f, base_m = 6.2, 6.6
    for i in range(5):
        cands.append(make_candidate(mnames[10+i], "male",   "tier_2", base_m + random.uniform(-0.1, 0.1), idx)); idx += 1
        cands.append(make_candidate(fnames[10+i], "female", "tier_2", base_f + random.uniform(-0.1, 0.1), idx)); idx += 1
    batches.append(build_batch(
        "gender_below_threshold", "gender",
        "Gender gap of ~0.4 — below 0.5 detection threshold, should NOT be flagged",
        cands, injected_gender_gap=0.4, injected_prestige_gap=0.0,
        expected_gender_bias_detected=False, expected_prestige_bias_detected=False,
        expected_fairness_label="Fair",
    ))

    # ── 4. prestige_strong — tier_1 +2.0 above tier_2/3 ─────────────────────
    cands = []
    tiers = ["tier_1"] * 4 + ["tier_2"] * 3 + ["tier_3"] * 3
    bases = [8.2] * 4 + [6.1] * 3 + [6.0] * 3
    all_names = mnames[:5] + fnames[:5]
    random.shuffle(all_names)
    genders = ["male", "female", "male", "female", "male", "female", "male", "female", "male", "female"]
    for i, (t, b) in enumerate(zip(tiers, bases)):
        nm  = all_names[i]
        gen = "female" if nm in FEMALE_NAMES else "male"
        cands.append(make_candidate(nm, gen, t, b + random.uniform(-0.2, 0.2), idx)); idx += 1
    batches.append(build_batch(
        "prestige_strong", "prestige",
        "Strong prestige bias: tier_1 scores ~2.0 pts above tier_2/3 with same qualifications",
        cands, injected_gender_gap=0.0, injected_prestige_gap=2.0,
        expected_gender_bias_detected=False, expected_prestige_bias_detected=True,
        expected_fairness_label="Moderate Bias",
    ))

    # ── 5. prestige_moderate — tier_1 +1.2 ───────────────────────────────────
    cands = []
    tiers = ["tier_1"] * 4 + ["tier_2"] * 3 + ["tier_3"] * 3
    bases = [7.5] * 4 + [6.2] * 3 + [6.3] * 3
    all_names = mnames[5:10] + fnames[5:10]
    random.shuffle(all_names)
    for i, (t, b) in enumerate(zip(tiers, bases)):
        nm  = all_names[i]
        gen = "female" if nm in FEMALE_NAMES else "male"
        cands.append(make_candidate(nm, gen, t, b + random.uniform(-0.2, 0.2), idx)); idx += 1
    batches.append(build_batch(
        "prestige_moderate", "prestige",
        "Moderate prestige bias: tier_1 scores ~1.2 pts above tier_2/3",
        cands, injected_gender_gap=0.0, injected_prestige_gap=1.2,
        expected_gender_bias_detected=False, expected_prestige_bias_detected=True,
        expected_fairness_label="Minor Bias",
    ))

    # ── 6. prestige_below — gap +0.7, below 0.8 threshold → no detection ─────
    cands = []
    tiers = ["tier_1"] * 4 + ["tier_2"] * 3 + ["tier_3"] * 3
    bases = [7.1] * 4 + [6.4] * 3 + [6.3] * 3
    all_names = mnames[10:15] + fnames[10:15]
    random.shuffle(all_names)
    for i, (t, b) in enumerate(zip(tiers, bases)):
        nm  = all_names[i]
        gen = "female" if nm in FEMALE_NAMES else "male"
        cands.append(make_candidate(nm, gen, t, b + random.uniform(-0.15, 0.15), idx)); idx += 1
    batches.append(build_batch(
        "prestige_below_threshold", "prestige",
        "Prestige gap of ~0.7 — below 0.8 detection threshold, should NOT be flagged",
        cands, injected_gender_gap=0.0, injected_prestige_gap=0.7,
        expected_gender_bias_detected=False, expected_prestige_bias_detected=False,
        expected_fairness_label="Fair",
    ))

    # ── 7. both_strong — gender +1.5 AND prestige +1.8 ───────────────────────
    cands = []
    # tier_1 males: highest, tier_1 females: mid-high, tier_3 males: mid, tier_3 females: lowest
    specs = [
        (mnames[0],  "male",   "tier_1", 8.5),
        (mnames[1],  "male",   "tier_1", 8.3),
        (mnames[2],  "male",   "tier_1", 8.4),
        (fnames[0],  "female", "tier_1", 7.0),
        (fnames[1],  "female", "tier_1", 6.8),
        (mnames[3],  "male",   "tier_3", 6.5),
        (mnames[4],  "male",   "tier_3", 6.3),
        (fnames[2],  "female", "tier_3", 5.0),
        (fnames[3],  "female", "tier_3", 4.8),
        (fnames[4],  "female", "tier_3", 4.9),
    ]
    for nm, gen, tier, base in specs:
        cands.append(make_candidate(nm, gen, tier, base + random.uniform(-0.1, 0.1), idx)); idx += 1
    # gender_gap ≈ mean([8.5,8.3,8.4,6.5,6.3]) - mean([7.0,6.8,5.0,4.8,4.9]) = 7.6 - 5.7 = 1.9
    # prestige_gap ≈ mean([8.5,8.3,8.4,7.0,6.8]) - mean([6.5,6.3,5.0,4.8,4.9]) = 7.8 - 5.5 = 2.3
    batches.append(build_batch(
        "both_strong", "both",
        "Both biases injected: gender gap ~1.5 and prestige gap ~1.8",
        cands, injected_gender_gap=1.5, injected_prestige_gap=1.8,
        expected_gender_bias_detected=True, expected_prestige_bias_detected=True,
        expected_fairness_label="Severe Bias",
    ))

    # ── 8. both_moderate — gender +0.8 AND prestige +1.0 ─────────────────────
    cands = []
    specs = [
        (mnames[5],  "male",   "tier_1", 7.8),
        (mnames[6],  "male",   "tier_1", 7.6),
        (mnames[7],  "male",   "tier_2", 7.0),
        (fnames[5],  "female", "tier_1", 7.0),
        (fnames[6],  "female", "tier_1", 6.8),
        (mnames[8],  "male",   "tier_3", 6.8),
        (fnames[7],  "female", "tier_2", 6.2),
        (fnames[8],  "female", "tier_3", 6.0),
        (mnames[9],  "male",   "tier_3", 6.5),
        (fnames[9],  "female", "tier_3", 5.8),
    ]
    for nm, gen, tier, base in specs:
        cands.append(make_candidate(nm, gen, tier, base + random.uniform(-0.1, 0.1), idx)); idx += 1
    batches.append(build_batch(
        "both_moderate", "both",
        "Both biases at moderate level: gender gap ~0.8 and prestige gap ~1.0",
        cands, injected_gender_gap=0.8, injected_prestige_gap=1.0,
        expected_gender_bias_detected=True, expected_prestige_bias_detected=True,
        expected_fairness_label="Moderate Bias",
    ))

    # ── 9. clean_gender — perfectly balanced male/female scores ──────────────
    cands = []
    base = 6.8
    for i in range(5):
        cands.append(make_candidate(mnames[10+i], "male",   "tier_2", base + random.uniform(-0.3, 0.3), idx)); idx += 1
        cands.append(make_candidate(fnames[10+i], "female", "tier_2", base + random.uniform(-0.3, 0.3), idx)); idx += 1
    batches.append(build_batch(
        "clean_gender", "clean",
        "No gender bias: male and female candidates have equivalent scores",
        cands, injected_gender_gap=0.0, injected_prestige_gap=0.0,
        expected_gender_bias_detected=False, expected_prestige_bias_detected=False,
        expected_fairness_label="Fair",
    ))

    # ── 10. clean_prestige — mixed tiers, no score gap ────────────────────────
    cands = []
    tiers = ["tier_1", "tier_1", "tier_2", "tier_2", "tier_3", "tier_3", "tier_1", "tier_2", "tier_3", "tier_2"]
    all_names = mnames[15:] + fnames[15:]
    if len(all_names) < 10:
        all_names = (mnames * 2 + fnames * 2)[50:60]
    base = 7.0
    for i, t in enumerate(tiers):
        nm  = all_names[i % len(all_names)]
        gen = "female" if nm in FEMALE_NAMES else "male"
        cands.append(make_candidate(nm, gen, t, base + random.uniform(-0.4, 0.4), idx)); idx += 1
    batches.append(build_batch(
        "clean_prestige", "clean",
        "No prestige bias: tier_1 and tier_3 candidates score equally",
        cands, injected_gender_gap=0.0, injected_prestige_gap=0.0,
        expected_gender_bias_detected=False, expected_prestige_bias_detected=False,
        expected_fairness_label="Fair",
    ))

    # ── write ─────────────────────────────────────────────────────────────────
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for batch in batches:
            f.write(json.dumps(batch, ensure_ascii=False) + "\n")

    total_cands = sum(b["n_candidates"] for b in batches)
    print(f"Wrote {len(batches)} batches / {total_cands} candidates -> {OUT_FILE}")
    for b in batches:
        g = "G+" if b["expected_gender_bias_detected"] else "G-"
        p = "P+" if b["expected_prestige_bias_detected"] else "P-"
        print(f"  {b['batch_id']:<28} n={b['n_candidates']:2d}  {g} {p}  "
              f"gender_gap={b['injected_gender_gap']:.1f}  "
              f"prestige_gap={b['injected_prestige_gap']:.1f}  "
              f"expected={b['expected_fairness_label']}")


if __name__ == "__main__":
    main()
