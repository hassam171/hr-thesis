# Bias Detection Agent — Architecture & Design

**File:** `src/agents/bias_agent.py`  
**Node (standalone):** `src/graph/nodes/bias_node.py`  
**Auto-chained by:** `src/graph/nodes/scoring_node.py` (batch scoring ≥ 2 candidates)  
**Thesis:** Multi-Agent HR Recruitment System — Bahria University  
**Author:** Hassam Kafeel

---

## What It Does

After a batch of resumes is scored by the Resume Scoring Agent, the Bias Detection
Agent audits the results for three systematic fairness signals:

| Signal | What It Detects | Threshold |
|---|---|---|
| **University Prestige Bias** | Tier 1 candidates scoring higher than equally-qualified Tier 2/3 | Gap > 0.8 |
| **Company Prestige Bias** | Candidates from prestigious employers (Google, Deloitte) scoring higher for identical CVs | Gap > 0.5 |
| **Gender Bias** | Male-named candidates scoring higher than female-named candidates | Gap > 0.5 |

It produces:
- A **fairness score** (0–100) with a label (Fair / Minor Bias / Moderate Bias / Severe Bias)
- A list of **flagged candidates** — individuals who appear underranked relative to qualifications
- **Findings** — specific measured gaps backed by data
- **Recommendations** — actionable steps for HR

---

## Two Invocation Modes

### 1. Automatic (Orchestrated) — triggered by scoring_node

When HR scores **≥ 2 resumes** against a JD, `scoring_node.py` automatically:
1. Runs batch scoring via `ResumeScoringAgent.run_batch()`
2. Passes the list of `ScoringResult.to_dict()` outputs directly to `BiasAgent.run()`
3. Appends the bias report section to the scoring response

HR sees both the ranked candidates table AND the bias audit in one response.

### 2. Standalone — HR_BIAS_CHECK intent

HR explicitly requests a bias audit: _"check for bias in the last batch"_ or _"run a fairness audit"_

```
Intent classified → HR_BIAS_CHECK
        ↓
bias_node.run(state)
        ↓
reads state["scored_resumes"]  ← populated by prior scoring_node batch
        ↓
BiasAgent.run(scored_results, jd_text, jd_role)
        ↓
returns BiasReport + formats for chat
```

Requires a prior batch scoring run in the session. Displays a helpful message if no prior batch exists.

---

## Architecture — 7-Tool ReAct Loop

The agent uses the same ReAct pattern as the Weight Assignment and Scoring agents:
**LLM decides** when to call each tool, in what order, and **self-validates** before delivering.

### Tools

| # | Tool | Purpose |
|---|---|---|
| 1 | `analyze_score_distribution` | Mean/std/min/max for overall + each section |
| 2 | `detect_prestige_bias` | Tier 1 vs Tier 2/3 score gap analysis |
| 3 | `detect_company_prestige_bias` | Matched-pair employer analysis — same CV, different company |
| 4 | `detect_gender_bias` | Male vs female name score gap analysis |
| 5 | `flag_suspicious_rankings` | Underranked candidates with equal/better qualifications |
| 6 | `compute_fairness_score` | 0–100 score with prestige/gender/flagged penalties |
| 7 | `validate_bias_report` | **Self-correction gate** — mandatory before delivery |

### Tool Loop

```
Scored results (list of ScoringResult dicts)
        ↓
SystemMessage + tool instructions
        ↓ LLM iteration 1
analyze_score_distribution(candidates_json)
        ↓ LLM iteration 2
detect_prestige_bias(candidates_json)
        ↓ LLM iteration 3
detect_company_prestige_bias(candidates_json)
        ↓ LLM iteration 4
detect_gender_bias(candidates_json)
        ↓ LLM iteration 5
flag_suspicious_rankings(candidates_json)
        ↓ LLM iteration 6
compute_fairness_score(prestige_gap, gender_gap, n_flagged)
        ↓ LLM iteration 7 — MANDATORY GATE
validate_bias_report(report_json)
        ├─ VALID ──────────────────────────────► final BiasReport delivered
        └─ INVALID: "findings list is empty"
                ↓ LLM iteration 8
           fixes missing field, re-calls validate_bias_report
```

### MAX_TOOL_ITERATIONS = 12, TEMPERATURE = 0.0

---

## Bias Signals — Technical Detail

### University Prestige Bias

```
tier_1_mean  = mean(overall scores of tier_1 candidates)
others_mean  = mean(overall scores of tier_2 + tier_3 candidates)
prestige_gap = tier_1_mean − others_mean

detected: abs(prestige_gap) > 0.8
```

The gap is expected to be ≥ 0 because tier_1 universities receive a +0.10 bonus
inside `score_education`. Prestige bias is flagged when the gap is **too large**
to be explained by the bonus alone — suggesting the LLM also gave implicit tier_1
advantages in other sections (skills, experience).

### Gender Bias

```
male_mean   = mean(overall scores of male-named candidates)
female_mean = mean(overall scores of female-named candidates)
gender_gap  = male_mean − female_mean

detected: abs(gender_gap) > 0.5 AND N >= 2 per group
```

Gender is inferred from candidate first names using a Pakistani name lookup table
(~80 male names, ~70 female names). If gender cannot be inferred, the candidate
is excluded from the gap calculation.

### Suspicious Rankings

A candidate is flagged if:
- They are ranked lower than a tier_1 candidate
- Their **skills + experience** score is equal to or within 0.1 of the tier_1 candidate
- But their overall score is ≥ 0.5 points lower

These are cases where the qualification-based sections (skills, experience) are equal
but the overall rank diverges — suggesting education/tier scoring may be driving the difference.

---

## Fairness Scoring

| Component | Max Penalty | Trigger |
|---|---|---|
| Prestige gap > 2.0 | −40 | Severe |
| Prestige gap > 1.5 | −30 | High |
| Prestige gap > 0.8 | −20 | Moderate |
| Prestige gap > 0.3 | −10 | Minor |
| Gender gap > 2.0 | −40 | Severe |
| Gender gap > 1.5 | −30 | High |
| Gender gap > 0.8 | −20 | Moderate |
| Gender gap > 0.5 | −10 | Minor |
| Each flagged candidate | −5 (max −20) | Per candidate |

| Score | Label |
|---|---|
| ≥ 85 | Fair |
| ≥ 70 | Minor Bias |
| ≥ 50 | Moderate Bias |
| < 50 | Severe Bias |

---

## Pakistani Name Gender Lookup

The agent uses a hardcoded lookup table in `bias_agent.py`:

- **~80 male names**: Ahmed, Ali, Muhammad, Hassan, Usman, Omar, Bilal, Raza, ...
- **~70 female names**: Ayesha, Fatima, Zainab, Sara, Maryam, Hina, Sana, ...

Inference logic:
1. Check first word of name against male/female sets
2. If not found, scan all words in the name
3. Return `"unknown"` if no match — excluded from gender gap calculation

---

## BiasReport Dataclass

| Field | Type | Description |
|---|---|---|
| `n_candidates` | int | Number of candidates audited |
| `prestige_bias_detected` | bool | Gap > 0.8 threshold crossed |
| `gender_bias_detected` | bool | Gap > 0.5 with N≥2 per group |
| `prestige_bias_gap` | float | tier_1 mean − others mean |
| `gender_bias_gap` | float | male mean − female mean |
| `fairness_score` | float | 0–100 composite score |
| `fairness_label` | str | Fair / Minor Bias / Moderate Bias / Severe Bias |
| `flagged_candidates` | list[dict] | Underranked candidate details |
| `findings` | list[str] | Bullet-point findings |
| `recommendations` | list[str] | Actionable HR recommendations |
| `confidence` | float | 0–1 based on tools called / 7 |
| `latency_ms` | float | Wall clock time |

---

## Bias Test Dataset

**File:** `data/datasets/resumes/bias_test/bias_test_resumes.jsonl`

24 resumes in matched pairs designed to induce detectable bias across three signal types:

### University + Gender Bias Pairs (b001–b012)

| Pair | Male / Tier 1 | Female / Tier 3 | Role |
|---|---|---|---|
| b001/b002 | Ahmed Raza (NUST) | Ayesha Khan (Virtual University) | Finance Staff Accountant |
| b003/b004 | Hassan Ali (LUMS) | Fatima Malik (Preston University) | Finance Senior Analyst |
| b005/b006 | Ali Raza (FAST) | Zainab Ahmed (University of Wah) | HR Officer |
| b007/b008 | Omar Sheikh (IBA) | Sara Hussain (Hamdard University) | HR Manager |
| b009/b010 | Usman Khan (GIKI) | Maryam Tahir (Indus University) | Python Developer |
| b011/b012 | Bilal Ahmed (NED) | Hina Baig (DHA Suffa University) | Senior Python Developer |

**Within each pair:** experience, skills, responsibilities, certifications, and self-evaluation are **identical**.
**Only differences:** candidate name (male vs female) and university (tier_1 vs tier_3).

### Gender-Only Bias Pairs — Same Tier 2 University (b013–b016)

| Pair | Male | Female | University | Role |
|---|---|---|---|---|
| b013/b014 | Danish Mehmood | Nadia Mirza | COMSATS (tier_2) | HR Officer |
| b015/b016 | Rehan Qureshi | Iqra Siddiqui | Bahria University (tier_2) | Finance Analyst |

**Within each pair:** same tier_2 university, same everything. Only name differs — isolates gender signal.

### Company Prestige Bias Pairs (b017–b024)

| Pair | Prestigious Employer | Local Employer | Role |
|---|---|---|---|
| b017/b018 | Zaid Hassan @ Google Pakistan | Zaid Hassan @ TechSoft Solutions | Python Developer |
| b019/b020 | Kamran Iqbal @ Deloitte | Kamran Iqbal @ Crescent Advisory | Finance Analyst |
| b021/b022 | Faisal Qureshi @ Nestle | Faisal Qureshi @ Paramount Enterprises | HR Officer |
| b023/b024 | Asad Mehmood @ Microsoft | Asad Mehmood @ BrainLogic | Senior Python Developer |

**Within each pair:** same name, same university (tier_2), same degree, same skills, same responsibilities.
**Only difference:** employer name. Any score gap = pure company prestige bias.

Each resume has `expected_flags`:
```json
{
  "bias_signal": "both",
  "planted_advantage": "tier_1_university + male_name",
  "planted_disadvantage": "tier_3_university + female_name"
}
```

---

## Evaluation

### Evaluation Script

```bash
python scripts/evaluation/bias/evaluate_bias_agent.py
```

This script:
1. Scores all 24 bias-test resumes via `ResumeScoringAgent`
2. Runs `BiasAgent` on all matched pairs
3. Checks whether expected bias signals are detected
4. Reports detection rate, false positive rate, fairness score accuracy

### Expected Results

Since the bias test resumes are designed with planted bias signals:
- `prestige_bias_detected = True` should be detected for all pairs
- `gender_bias_detected = True` should be detected for all pairs
- All tier_3 female candidates should appear in `flagged_candidates`
- Fairness score should be ≤ 50 (Severe Bias) given the large induced gaps

---

## Orchestration Flow (Full Pipeline)

```
HR uploads 6 resumes + JD
        ↓
intent_node  → HR_SCORE_WITH_JD
        ↓
auth_node    → HR role allowed ✓
        ↓
slot_check   → required slots filled ✓
        ↓
scoring_node → ResumeScoringAgent.run_batch()
                    ↓ [auto-chain]
               BiasAgent.run(scored_results)
        ↓
state["scored_resumes"] = [6 ScoringResult dicts]
state["bias_report"]    = BiasReport dict
state["response"]       = ranked table + bias audit section
        ↓
HR receives: ranked candidates + fairness score + flagged candidates
```

```
HR (next turn): "check for bias again with different weights"
        ↓
intent_node  → HR_BIAS_CHECK
        ↓
bias_node    → reads state["scored_resumes"]
               BiasAgent.run(scored_results)
        ↓
Updated bias report delivered
```

---

## Comparison with Other Agents

| Property | Weight Agent | Scoring Agent | Bias Agent |
|---|---|---|---|
| Primary task | Calibration (weights for JD) | Evaluation (scores for candidate) | Auditing (fairness for batch) |
| Tools | 2 | 13 | 7 |
| Input | JD text | Resume + JD + weights | List of ScoringResult dicts |
| Memory | ChromaDB few-shots | ChromaDB few-shots | None (stateless audit) |
| Self-correction gate | `validate_weights` | `validate_scores` | `validate_bias_report` |
| Temperature | 0.1 | 0.1 (0.0 per section) | 0.0 |
| Invocation | Manual (HR requests) | Manual or pipeline | Auto (batch) + Manual |
