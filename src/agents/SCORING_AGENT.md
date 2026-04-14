# Resume Scoring Agent — Architecture & Design

**File:** `src/agents/resume_scoring_agent.py`  
**Node:** `src/graph/nodes/scoring_node.py`  
**Thesis:** Multi-Agent HR Recruitment System — Bahria University  
**Author:** Hassam Kafeel

---

## What It Does

Given a candidate resume and (optionally) a job description, the Resume Scoring Agent
produces a structured evaluation with:

- A **weighted section score** for each of five resume sections, where each section
  is scored out of its assigned weight and all weights sum to **10.0**
- An **overall score** (0.0–10.0) derived by summing section scores
- A **fit level** classification (Poor / Weak / Moderate / Good / Excellent Fit)
- Top **strengths** and **gaps** from the LLM's reasoning
- A **university tier** assessment using a Pakistani institution database
- **Confidence scoring** (0.0–1.0) reflecting how much context the agent had

| Section | Weight Range | What It Measures |
|---|---|---|
| `basic_info` | 0.5–1.5 | Contact completeness, photo, location professionalism |
| `skills` | 2.0–4.0 | Required + preferred skill overlap with JD |
| `experience` | 2.0–5.0 | Years, domain relevance, seniority alignment |
| `education` | 1.0–3.0 | Degree match, field relevance, university tier |
| `self_evaluation` | 0.5–1.5 | Objective / summary alignment with role |

Weights are retrieved from the same ChromaDB store used by the Weight Assignment Agent —
they are never hard-coded per run.

---

## Input Modes

| Mode | What Is Provided | How Agent Handles It |
|---|---|---|
| A — Resume file + JD text | `resume_file_path`, `jd_text` | Parses resume via ResumeExtractorAgent, loads JD requirements |
| B — Candidate ID + role title | `candidate_id`, `role_title` | Loads extracted JSON from DB, queries ChromaDB by role title |
| C — Batch | Multiple file paths, one JD | Loops Mode A, returns ranked list sorted by overall score |

**JD-only case** (no resume): the agent redirects the user to the Weight Assignment Agent
instead of attempting to score, since scoring requires a candidate.

---

## Architecture — 13-Tool ReAct Loop

The agent uses LangChain's `bind_tools()` so the **LLM decides** when to call each tool
and in what order. Python does not hard-code the sequence.

### Tools

| # | Tool | Purpose |
|---|---|---|
| 1 | `load_candidate_profile` | Fetch extracted JSON from `candidates` DB table |
| 2 | `parse_resume_file` | PDF/DOCX/TXT → text → structured sections via ResumeExtractorAgent |
| 3 | `load_jd_requirements` | LLM extracts required_degree, min_years, required_skills, domain from JD |
| 4 | `retrieve_jd_weights` | ChromaDB: nearest JD weights (same store as WeightAgent) |
| 5 | `retrieve_scoring_examples` | ChromaDB `scoring_examples`: past HR-validated scorings for calibration |
| 6 | `lookup_university_tier` | JSON tier lookup — NUST/LUMS = tier_1, Bahria/COMSATS = tier_2, unknown = tier_3 |
| 7 | `score_basic_info` | Contact completeness → score out of weight |
| 8 | `score_education` | Degree + field + tier → score out of weight |
| 9 | `score_experience` | Years + domain + seniority → score out of weight |
| 10 | `score_skills` | Exact + fuzzy skill overlap → score out of weight |
| 11 | `score_self_evaluation` | Objective alignment → score out of weight |
| 12 | `validate_scores` | **Self-correction gate** — checks all 5 scores against weights; returns INVALID with specific error if any score exceeds its weight or total > 10; LLM must re-call the offending scorer and retry |
| 13 | `store_scoring_feedback` | HR correction → DB + ChromaDB (learning loop) |

### Tool-Calling Loop (max 18 iterations)

```
Resume + JD input
      │
      ▼
SystemMessage: TOOL_INSTRUCTIONS (scoring rubric + 8-step protocol)
HumanMessage:  "Score this candidate for the role: [role]"
      │
      ▼ LLM iteration 1
LLM → parse_resume_file(file_path)
      │
      ▼ LLM iteration 2
LLM → load_jd_requirements(jd_text)
      │
      ▼ LLM iteration 3
LLM → retrieve_jd_weights(role_title, jd_text)
      │
      ▼ LLM iteration 4
LLM → retrieve_scoring_examples(jd_text, jd_role)
      │
      ▼ LLM iteration 5
LLM → lookup_university_tier(institution_name)
      │
      ▼ LLM iterations 6-10
LLM → score_basic_info(...), score_education(...), score_experience(...),
       score_skills(...), score_self_evaluation(...)
      │
      ▼ LLM iteration 11 — MANDATORY SELF-CORRECTION GATE
LLM → validate_scores('{"basic_info": X, "skills": X, ...}')
      │
      ├─ VALID ────────────────────────────────► LLM delivers final summary
      │
      └─ INVALID: "skills score 3.2 exceeds weight 2.5"
              │
              ▼ LLM iteration 12
         LLM → score_skills(...)   ← re-calls with corrected value
              │
              ▼ LLM iteration 13
         LLM → validate_scores(...)  ← retries until VALID
```

Each scoring tool invokes a **second LLM call** internally (temperature=0.0)
with a structured rubric. `validate_scores` is the final gate before delivery —
the LLM cannot bypass it.

### Why this is agentic

- The LLM **decides** when to call `lookup_university_tier` vs skipping it when no institution is named
- The LLM **combines** retrieval context (few-shot examples) with section-level rubric calls
- The LLM **self-corrects** when `validate_scores` returns INVALID — reads the error, re-calls the specific scorer, retries
- The LLM **adapts** to the input mode (file vs candidate_id) without Python branching the prompt
- This is the **ReAct pattern** (Yao et al. 2022): Reason → Act → Observe → **Self-Correct** → Repeat

---

## University Tier System

Pakistani institution rankings are stored in `data/university_tiers.json`:

| Tier | Examples | Score Bonus |
|---|---|---|
| tier_1 | NUST, LUMS, IBA, FAST-NUCES, GIKI, NED, UET Lahore, PIEAS | +0.10 |
| tier_2 | Bahria, COMSATS, QAU, Punjab, Karachi, Szabist, Air University | 0.00 |
| tier_3 | Virtual University, AIOU, unrecognised institutions | −0.05 |
| unknown | Not in database | 0.00 |

International elite universities (MIT, Stanford, Oxford, etc.) are also in tier_1.
The bonus is applied inside `score_education` to the LLM-computed base score.

---

## Confidence Scoring

After the tool loop, a confidence score (0.0–1.0) is computed from four signals:

| Signal | Max | What It Measures |
|---|---|---|
| S1 — Tool coverage | 0.25 | All 5 section scorers + `retrieve_jd_weights` + `validate_scores` called |
| S2 — Attempts penalty | 0.25 | Clean first-pass (0.25); −0.05 per retry, format error, or extra validate cycle |
| S3 — Context richness | 0.25 | `load_jd_requirements` called AND candidate profile loaded |
| S4 — Learning signal | 0.25 | `scoring_examples` retrieved from ChromaDB (not cold-start) |

**Confidence bands:**

| Score | Level |
|---|---|
| ≥ 0.85 | very_high |
| ≥ 0.70 | high |
| ≥ 0.50 | medium |
| ≥ 0.30 | low |
| < 0.30 | very_low |

---

## Fit Level Bands

| Overall Score | Fit Level |
|---|---|
| 8.5–10.0 | Excellent Fit |
| 7.0–8.4 | Good Fit |
| 5.0–6.9 | Moderate Fit |
| 3.0–4.9 | Weak Fit |
| 0.0–2.9 | Poor Fit |

---

## Human Feedback Loop (Long-Term Memory)

```
HR disagrees with score
        ↓
store_scoring_feedback tool called
        ↓
scoring_feedback table (SQLite) — permanent correction record
        ↓
ChromaDB scoring_examples collection — new few-shot entry
        ↓
Next agent.run() retrieves this via retrieve_scoring_examples
  — hr_validated=True means it is treated as high-trust calibration
```

The agent learns from HR corrections without any retraining. Each correction improves
future scoring for similar candidates and roles.

---

## Database Tables

| Table | Purpose |
|---|---|
| `scoring_results` | Stores every scoring run — section scores, weights, fit level, confidence, DB id |
| `scoring_feedback` | Stores HR corrections — original scores, corrected scores, comments |

The `scoring_results.db_id` is returned in the chat response so HR can reference it when providing corrections:
> "correct scoring 42 — experience should be 3.5 not 2.0"

---

## ChromaDB Collections

| Collection | Purpose |
|---|---|
| `jd_few_shot_weights` | Weight Assignment Agent's store — queried by `retrieve_jd_weights` |
| `scoring_examples` | Pre-seeded with 15 annotated pairs, grows with every HR-corrected run |

### Few-Shot Seeding (no cold start)

Unlike the weight agent where ChromaDB is seeded from `few_shot_weights.jsonl`,
the scoring agent is seeded from `data/ground_truth/scoring/scoring_few_shot.jsonl`
— 15 human-annotated pairs selected to cover all three domains and all five fit levels.

Run once before any evaluation (also run by the evaluation pipeline automatically):
```
python scripts/tools/seed_scoring_examples.py --clear
```

**What is stored as the embedding document:** the full JD text (~1000 chars).
This is why retrieval is semantically meaningful — a "Senior Finance Analyst" JD will
retrieve finance-domain scoring examples ahead of HR or IT examples, and within finance,
senior-level JDs will rank closer to other senior JDs than to junior ones.

**Retrieval at run time:**
```
query = jd_text[:1500]         ← full JD text of the current job
result = query_collection("scoring_examples", query, n_results=3)
```

This is the same mechanism as weight assignment: embed the JD, find the L2-nearest
examples, inject them into the scoring prompt as calibration.

### Train / Test Split for Evaluation

| File | N pairs | Purpose |
|---|---|---|
| `scoring_few_shot.jsonl` | 15 | Seed ChromaDB — excluded from evaluation |
| `scoring_gt.jsonl` | 66 total, ~51 held-out | Evaluation set |

The 15 seed pairs are stratified: 5 finance + 5 HR + 5 Python, each covering
Poor / Weak / Moderate / Good / Excellent fit levels where possible.

---

## Configuration

| Parameter | Value | Location |
|---|---|---|
| Model | `llama-3.3-70b-versatile` | `Config.GROQ_MODEL` |
| Temperature | 0.1 (low, not 0 — slight variation for different candidates) | `TEMPERATURE` in agent |
| Section scoring temperature | 0.0 (fully deterministic) | per-tool LLM calls |
| Max tool iterations | 14 | `MAX_TOOL_ITERATIONS` |
| Relevance threshold | 1.1 (L2 distance) | `Config.RELEVANCE_THRESHOLD` |

---

## Comparison with Weight Assignment Agent

| Property | Weight Assignment Agent | Resume Scoring Agent |
|---|---|---|
| Primary task | Calibration (5 continuous weights for a JD) | Evaluation (5 section scores for a candidate) |
| Tools | 2 | 13 |
| LLM calls per run | 1–4 (loop) | 7–12 (loop + per-section) |
| Inputs | JD text only | Resume + JD + weights + few-shots |
| Memory | ChromaDB `jd_few_shot_weights` | ChromaDB `scoring_examples` |
| Output | 5 weights summing to 10.0 | 5 scores summing to ≤10.0, fit level, strengths/gaps |
| Learning | HR weight corrections → ChromaDB | HR score corrections → ChromaDB |
| Failure mode | Normalization fallback | Missing sections default to 0 |

---

## Evaluation Design

### Ground Truth

66 human-annotated resume-JD pairs (22 resumes × 3 JDs each — matched + mismatched)
across Finance, HR, and Python/IT domains. Annotated by Claude acting as an HR expert
using `docs/prompts/scoring_annotator_prompt.md`.

### Two Evaluation Modes (matching Weight Agent ablation)

| Mode | `retrieve_scoring_examples` | Purpose |
|---|---|---|
| Few-shot (default) | Enabled — queries ChromaDB seeded with 15 GT pairs | Primary result |
| Zero-shot (`--zero-shot`) | Disabled — agent sees JD + weights only | Ablation: does few-shot help? |

### Metrics

| Metric | Description |
|---|---|
| MAE | Mean absolute error vs GT overall score |
| ME | Signed bias (+= overscore) |
| RMSE | Penalises large errors more than MAE |
| Pearson r | Ordinal ranking correlation |
| Exact fit % | Fit level exactly matches GT |
| Within-1 % | Fit level ≤ 1 band from GT |

Reported: overall + per-section + per-domain (Finance/HR/Python) + matched vs mismatched.

### Running the Evaluation

```bash
# Seed ChromaDB first (once)
python scripts/tools/seed_scoring_examples.py --clear

# Few-shot evaluation (~51 held-out pairs)
python scripts/evaluation/scoring/evaluate_scoring_agent.py

# Zero-shot ablation
python scripts/evaluation/scoring/evaluate_scoring_agent.py --zero-shot

# Quick sanity check (6 pairs)
python scripts/evaluation/scoring/evaluate_scoring_agent.py --limit 6

# Full pipeline (seed + few-shot + zero-shot + figures + PDF)
python scripts/evaluation/run_all_evaluations.py --agent scoring
```

### Results

| Metric | Few-Shot | Zero-Shot |
|---|---|---|
| MAE | *see latest scoring_eval_*few_shot*.json* | *see latest scoring_eval_*zero_shot*.json* |
| Pearson r | *see latest eval* | *see latest eval* |
| Exact fit % | *see latest eval* | *see latest eval* |

Full evaluation report: `evaluations/scoring/thesis_figures/scoring_evaluation_report.pdf`
