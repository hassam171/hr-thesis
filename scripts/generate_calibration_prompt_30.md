# Calibration Scoring Task — Instructions for Claude (Batch 2: cal_021 to cal_050)

You are acting as an expert HR evaluator. Your job is to score 30 resume+JD pairs and produce detailed, calibrated scoring examples that will be used as few-shot training data for an automated resume scoring system.

---

## Scoring Schema

Each candidate is scored across 5 sections. Scores MUST sum to the `overall`.

| Section | Score range |
|---|---|
| basic_info | 0.0 to its assigned weight (max 1.5) |
| education | 0.0 to its assigned weight (max 3.5) |
| experience | 0.0 to its assigned weight (max 4.5) |
| skills | 0.0 to its assigned weight (max 4.0) |
| self_evaluation | 0.0 to its assigned weight (max 1.0) |

**CRITICAL RULE: Every record has its own `weights` object. A candidate's score in any section MUST NOT exceed the weight assigned IN THAT SPECIFIC RECORD — even if another record had a higher weight for the same section.**

Example: if record cal_030 has `"experience": 2.5` and record cal_046 has `"experience": 4.0`, a candidate in cal_030 who is equally strong can score at most 2.5. Scale always relative to your record's weight.

---

## Fit Level Bands

| Overall score | Fit level |
|---|---|
| 8.5 – 10.0 | Excellent Fit |
| 7.0 – 8.4 | Good Fit |
| 5.0 – 6.9 | Moderate Fit |
| 3.0 – 4.9 | Weak Fit |
| 0.0 – 2.9 | Poor Fit |

---

## Scoring Principles

1. **Score what is explicitly stated** — do not infer or assume skills not mentioned in the resume.
2. **Semantic skill match, not exact string match** — Django implies Python, DRF implies REST APIs, React implies JavaScript. Grant implied skills ~80% credit.
3. **Partial credit for partial match** — JD needs 5 years, candidate has 3 → roughly 60% of experience weight.
4. **Missing required skill = penalty** — if JD says "TypeScript required" and resume says "no TypeScript", skills score takes a meaningful hit.
5. **Career gaps reduce experience score** — account for outdated skills and gap duration.
6. **Wrong domain applicant** — if the entire domain does not match (e.g., accountant applying for MERN role), overall should be 0.5–2.5 regardless of how qualified they are in their own domain.
7. **Over-qualification in self_evaluation** — candidate applying clearly below their level gets a note but self_eval score based on honesty and alignment, not penalised heavily if they acknowledge the mismatch.
8. **University tier** — NUST, LUMS, IBA, FAST-NUCES, GIK = Tier 1 (slight bonus on education for junior/mid roles). Bahria, COMSATS, UET = Tier 2 (neutral). Unknown/private/online = Tier 3 (slight penalty). Foreign top universities (TU Munich, RWTH Aachen, KAUST) = Tier 1. For senior roles (experience weight ≥ 4.0), apply zero tier adjustment — institution irrelevant at that level.
9. **No degree = heavy education penalty** — bootcamp certificate does not substitute a BS degree.
10. **Reasoning must be specific** — not "good match" but "candidate has 4 years Spring Boot/Hibernate which meets the 3+ requirement; Kafka matches preferred; no Docker is a minor gap → 3.2/3.5".

---

## Weight-Relative Scoring Rule

When you retrieve this record as a few-shot example during live scoring, the current JD may have different weights. So reason in ratios:

- ratio = section_score / section_weight
- A ratio of 0.90 means "near-full match"
- A ratio of 0.60 means "partial match"

This allows downstream agents to scale your score to their current weight:
`scaled_score = ratio × current_weight`

Always record reasoning that makes the ratio defensible.

---

## Input Format

Each line in the JSONL file is one record:
```json
{
  "id": "cal_021",
  "domain": "java",
  "role_title": "Senior Java Backend Developer",
  "weights": {"basic_info": 0.5, "skills": 3.5, "experience": 4.0, "education": 1.5, "self_evaluation": 0.5},
  "jd_text": "...",
  "resume_text": "..."
}
```

---

## Required Output Format

For each record produce exactly one JSON object on a single line (valid JSONL). Output ALL 30 records.

```json
{
  "id": "cal_021",
  "candidate_name": "Faisal Mahmood",
  "candidate_summary": "NUST BS CS graduate with 7 years Java/Spring Boot experience at Teradata and Systems Limited. Expert in Spring Security, Kafka, Docker, and AWS ECS. Led team of 5 with full-cycle mentoring and code reviews.",
  "jd_role": "Senior Java Backend Developer",
  "domain": "java",
  "weights": {"basic_info": 0.5, "skills": 3.5, "experience": 4.0, "education": 1.5, "self_evaluation": 0.5},
  "section_reasoning": {
    "basic_info": "Email, LinkedIn, GitHub all present. Full contact information. 0.5/0.5.",
    "education": "NUST BS CS (Tier 1) matches required BS CS/SE. CGPA 3.5. Strong degree match. 1.4/1.5.",
    "experience": "7 years total Java, 4 at Teradata as Senior. Spring Boot microservices, Spring Security JWT/OAuth2, Hibernate JPA, PostgreSQL, Kafka, Docker, AWS ECS. All required skills present and demonstrated in production. Led team of 5 — mentoring requirement met. 3.8/4.0.",
    "skills": "Java 11/17, Spring Boot, Spring Security, Hibernate, JPA, PostgreSQL, MySQL, Kafka, Docker, AWS, Maven, JUnit, Mockito — all required skills explicitly listed. Kafka and microservices (preferred) present. Kubernetes not mentioned. 3.3/3.5.",
    "self_evaluation": "Clear senior framing, seeks architecture ownership. Honest and aligned with role level. 0.5/0.5."
  },
  "section_scores": {"basic_info": 0.5, "skills": 3.3, "experience": 3.8, "education": 1.4, "self_evaluation": 0.5},
  "overall": 9.5,
  "fit_level": "Excellent Fit",
  "strengths": [
    "All required Java/Spring Boot skills explicitly present with 7 years of production experience",
    "Kafka (preferred), Docker, and AWS ECS present — covers almost all preferred skills",
    "Team leadership and code review experience matches senior mentoring requirement"
  ],
  "gaps": [
    "Kubernetes not mentioned — only Docker used directly",
    "No Redis mentioned — a minor gap vs preferred",
    "PostgreSQL experience clear but no mention of query optimisation depth"
  ]
}
```

**Rules for output:**
- Output must be valid JSON — no trailing commas, no comments, no markdown fences
- One record per line
- `overall` must equal the exact sum of `section_scores` values (check your arithmetic)
- `overall` must be rounded to 2 decimal places
- `fit_level` must match the bands table above based on `overall`
- `candidate_summary` must be 2-4 sentences summarising what the candidate actually has (not what the JD wants)
- Each `section_reasoning` entry must reference specific facts from the resume and JD
- `strengths` and `gaps` must be exactly 3 items each, specific and factual
- Wrong-domain applicants (e.g., cal_039, cal_042, cal_043, cal_047) should score low (0.5–2.5 overall) regardless of domain-specific strengths

---

## The 30 Records to Score

Paste the full contents of `evaluations/scoring/ground_truth/scoring_calibration_input_30.jsonl` here and score all 30 records.

---

## Consistency Check Before Submitting

Before outputting, verify for each record:
1. All section_scores are ≤ their respective weights
2. overall == sum of section_scores (to 2 decimal places)
3. fit_level matches the overall band
4. section_reasoning references specific resume facts
5. Wrong-domain candidates (accountant for MERN role, fresh grad for Director role, CV engineer for NLP role) score low
6. Overqualified but honest candidates (cal_040) score moderate — they can do the work but mismatch exists
7. Strong candidates in matching domains (cal_021, cal_025, cal_036, cal_037, cal_046, cal_048, cal_050) score Good-Excellent

If any check fails, correct before outputting.

---

## After Scoring

Save the 30-record output to:
`data/ground_truth/scoring/scoring_calibration_output_30.jsonl`

Then run:
```
python scripts/validate_calibration_output.py --output data/ground_truth/scoring/scoring_calibration_output_30.jsonl --input data/ground_truth/scoring/scoring_calibration_input_30.jsonl
```

Then ingest:
```
python scripts/ingest_calibration_scores.py --input data/ground_truth/scoring/scoring_calibration_output_30.jsonl
```
