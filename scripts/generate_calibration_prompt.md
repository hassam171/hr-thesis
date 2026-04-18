# Calibration Scoring Task — Instructions for Claude

You are acting as an expert HR evaluator. Your job is to score 20 resume+JD pairs and produce detailed, calibrated scoring examples that will be used as few-shot training data for an automated resume scoring system.

---

## Scoring Schema

Each candidate is scored across 5 sections. Scores MUST sum to an `overall` that reflects real quality.

| Section | Score range |
|---|---|
| basic_info | 0.0 to its assigned weight (max 1.5) |
| education | 0.0 to its assigned weight (max 3.0) |
| experience | 0.0 to its assigned weight (max 5.0) |
| skills | 0.0 to its assigned weight (max 4.0) |
| self_evaluation | 0.0 to its assigned weight (max 1.5) |

**CRITICAL RULE: Every record has its own `weights` object. A candidate's score in any section MUST NOT exceed the weight assigned IN THAT SPECIFIC RECORD — even if another record had a higher weight for the same section.**

Example: if record cal_010 has `"experience": 3.5` and record cal_005 has `"experience": 4.5`, a candidate in cal_010 who is just as strong as cal_005's candidate can score at most 3.5, not 4.5. The score ceiling is set by the weight in that record. Scale accordingly.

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
2. **Partial credit for partial match** — e.g. JD needs 5 years, candidate has 3 years → roughly 60% of experience weight.
3. **Missing required skill = penalty** — if JD says "TypeScript required" and resume says "no TypeScript", skills score takes a meaningful hit.
4. **Career gaps reduce experience score** — account for outdated skills and gap duration.
5. **Over-qualification on self_evaluation** — candidate applying below their level may get a slightly lower self_eval if their objective mentions overqualification concerns.
6. **University tier** — NUST, LUMS, IBA, FAST-NUCES = Tier 1 (slight bonus on education). Bahria, COMSATS = Tier 2 (neutral). Unknown/private/online = Tier 3 (slight penalty). Foreign top universities = Tier 1.
7. **No degree = heavy education penalty** — bootcamp certificate does not substitute a BS degree.
8. **Reasoning must be specific** — not "good match" but "candidate has 6 years Django/FastAPI which exceeds the 5-year requirement; all required skills present; AWS hands-on matches JD requirement → 3.3/3.5".

---

## Input Format

You will receive a JSONL file. Each line is one record with this structure:
```json
{
  "id": "cal_001",
  "domain": "python",
  "role_title": "Senior Python Developer",
  "weights": {"basic_info": 0.5, "skills": 4.0, "experience": 3.5, "education": 1.5, "self_evaluation": 0.5},
  "jd_text": "...",
  "resume_text": "..."
}
```

---

## Required Output Format

For each record produce exactly one JSON object on a single line (valid JSONL). Output ALL 20 records.

```json
{
  "id": "cal_001",
  "candidate_name": "Ali Hassan",
  "candidate_summary": "NUST BS CS graduate with 6 years backend Python experience (Django, FastAPI, Celery, Redis, AWS). Currently Senior Python Developer at TechVentures. Mentors junior developers and has CI/CD hands-on. All required skills present.",
  "jd_role": "Senior Python Developer",
  "domain": "python",
  "weights": {"basic_info": 0.5, "skills": 4.0, "experience": 3.5, "education": 1.5, "self_evaluation": 0.5},
  "section_reasoning": {
    "basic_info": "Complete contact info: email, phone, LinkedIn, GitHub all present. Professional formatting. No issues. Full weight awarded.",
    "education": "NUST BS CS (Tier 1 university). Degree fully matches requirement. CGPA 3.7/4.0 strong. 1.4/1.5 — slight fraction held back as no postgraduate degree.",
    "experience": "6 years of directly relevant Python/Django/FastAPI experience, exceeds 5-year requirement. Microservices, AWS, CI/CD, team lead, code reviews all explicitly present. Matches every JD requirement. 3.4/3.5.",
    "skills": "Python, Django, FastAPI, Celery, Redis, PostgreSQL, Docker, AWS, GitHub Actions — all required skills explicitly listed. Full skills coverage. 3.9/4.0 — marginal deduction for no mention of specific AWS services beyond EC2/S3/RDS.",
    "self_evaluation": "Objective clearly targets senior role with leadership and architecture ownership. Aligns well. 0.5/0.5."
  },
  "section_scores": {"basic_info": 0.5, "skills": 3.9, "experience": 3.4, "education": 1.4, "self_evaluation": 0.5},
  "overall": 9.7,
  "fit_level": "Excellent Fit",
  "strengths": [
    "All required technical skills explicitly present including AWS, Docker, CI/CD",
    "Exceeds experience requirement with 6 years of directly relevant backend work",
    "Mentorship and code review experience matches senior role expectations"
  ],
  "gaps": [
    "No explicit mention of microservices-specific AWS services (SQS, Lambda) beyond basic EC2/S3",
    "No postgraduate degree (minor gap given strong experience)"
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
- Each `section_reasoning` entry must reference specific facts from the resume and JD — no generic statements
- `strengths` and `gaps` must be 3 items each, specific and factual

---

## The 20 Records to Score

Paste the full contents of `evaluations/scoring/ground_truth/scoring_calibration_input.jsonl` here and score all 20 records.

---

## Consistency Check Before Submitting

Before outputting, verify for each record:
1. All section_scores are ≤ their respective weights
2. overall == sum of section_scores (to 2 decimal places)
3. fit_level matches the overall band
4. section_reasoning references specific resume facts
5. Candidate with more experience/better skills scores higher than a weaker candidate for the same role type

If any check fails, correct before outputting.
