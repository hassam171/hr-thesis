# Score Explanation Agent — Architecture & Design

**File:** `src/agents/explain_agent.py`  
**Node:** `src/graph/nodes/explain_node.py`  
**Intent:** `HR_EXPLAIN_SCORE`  
**Thesis:** Multi-Agent HR Recruitment System — Bahria University  
**Author:** Hassam Kafeel

---

## What It Does

Given a scored candidate, the agent fetches all relevant context and produces
**1–2 concise sentences** (30–80 words) explaining why the candidate received
their score — covering key strength, key gap, JD weight rationale, bias
transparency, and peer rank.

This is **Explainable AI (XAI)** applied to HR: HR must be able to read the
explanation and understand the reasoning behind the score before acting on it.
Relevant to EU AI Act obligations for high-risk AI systems used in employment.

---

## Why It Is a Full ReAct Agent (Not an LLM Wrapper)

An LLM wrapper would be: `llm.invoke("here is the score, explain it")`.
That fails because HR asks *"explain candidate 42"* — the data is not in
memory. The agent must **actively gather context** before it can explain:

| Tool | Why it is needed |
|---|---|
| `load_scoring_result` | HR says "explain Ahmed" — agent fetches the full result from DB |
| `load_jd_weights_context` | To explain *why* skills was weighted 3.0, agent queries ChromaDB for weight rationale |
| `check_bias_flags` | If BiasAgent flagged this candidate, explanation MUST include a transparency note |
| `compare_to_batch` | To say "ranked 3rd of 6" agent fetches peer scores from the same session |
| `validate_explanation` | Self-correction gate — rejects explanations that are too short, too long, or missing bias note |

Without these tools the LLM has no data. That is the ReAct pattern:
**Reason about what to fetch → Act by calling tools → Observe data → Synthesise explanation → Self-correct**.

---

## Architecture — 5-Tool ReAct Loop

```
HR: "Why did Ahmed score 6.2?"
        ↓
SystemMessage + TOOL_INSTRUCTIONS
        ↓ LLM iteration 1
load_scoring_result("Ahmed")        ← fetch section scores, weights, strengths, gaps
        ↓ LLM iteration 2
load_jd_weights_context(jd_role)    ← why was skills weighted 3.0?
        ↓ LLM iteration 3
check_bias_flags("Ahmed")           ← was he flagged by BiasAgent?
        ↓ LLM iteration 4
compare_to_batch("Ahmed", role)     ← ranked 3rd of 6, 0.8 pts behind top
        ↓ LLM iteration 5 — MANDATORY GATE
validate_explanation(explanation_json)
        ├─ VALID ──────────────────────────────► 1-2 sentence explanation delivered
        └─ INVALID: "too long" / "missing bias note"
                ↓ LLM iteration 6
           fixes explanation, re-calls validate_explanation
```

**MAX_TOOL_ITERATIONS = 10, TEMPERATURE = 0.2**

Temperature is slightly warmer than other agents (0.2 vs 0.0) because
explanation is prose — natural-sounding language benefits from slight
variation, unlike deterministic numeric scoring.

---

## Tools

### 1. `load_scoring_result(candidate_identifier)`
- Input: DB id (integer) or candidate name (string)
- If `scoring_result` is already loaded in session state, returns it without a DB call
- Falls back to DB lookup: searches `scoring_results` table by id or name
- Returns: section_scores, weights, strengths, gaps, university_tier, fit_level, overall, jd_role

### 2. `load_jd_weights_context(jd_role, jd_text)`
- Queries ChromaDB `jd_few_shot_weights` collection with the JD text or role title
- Returns 2 nearest similar JDs and their weights
- Provides rationale for why section weights were set as they were
- Enables the agent to explain: *"Skills was weighted highest because this is a technical Python role"*

### 3. `check_bias_flags(candidate_name)`
- Checks the BiasReport (if one exists in session) for this candidate's name
- If flagged: returns flag details (tier, reason, recommendation)
- If not flagged but batch had bias signal: notes the batch-level concern
- If no BiasReport: uses university tier from scoring result to compute a partial note
- **The explanation must always include a bias/fairness sentence, even if "no flags detected"**

### 4. `compare_to_batch(candidate_name, jd_role)`
- Fetches peer scores from `state["scored_resumes"]` or DB
- Sorts by overall score, finds this candidate's rank position
- Returns: rank (e.g. "3rd of 6"), gap to top, score spread interpretation
- If no batch exists (single-resume scoring): returns "N/A"

### 5. `validate_explanation(explanation_json)`
Mandatory self-correction gate. Rejects if:
- `< 30 words` — too brief to be useful
- `> 80 words` — too long, HR wants concise
- Missing key section names (skills, experience, education)
- Missing bias/fairness mention (tier, bias, flag, university, fairness)
- Missing weight/importance mention

Returns `VALID` or `INVALID` with specific error message. LLM must fix and retry.

---

## Output

### ExplainResult Dataclass

| Field | Type | Description |
|---|---|---|
| `candidate_name` | str | Candidate's name |
| `jd_role` | str | Role being applied for |
| `overall_score` | float | Score out of 10 |
| `fit_level` | str | Poor/Weak/Moderate/Good/Excellent Fit |
| `explanation` | str | 1–2 sentence explanation (30–80 words) |
| `bias_flag_noted` | bool | True if BiasAgent had flagged this candidate |
| `peer_rank` | str | e.g. "3rd of 6" or "N/A" |
| `confidence` | float | 0–1, based on tools called / 5 |
| `latency_ms` | float | Wall clock time |

### Example Output

> Ahmed Raza scored 6.2/10 (Good Fit) for Senior Finance Analyst — strong financial modelling skills and 5 years of relevant FP&A experience drove a high experience score (3.8/5.0), but gaps in IFRS certification and advanced ERP tools limited the skills section (2.1/3.0); ranked 2nd of 6 candidates with no bias flags detected (Tier 1 university, +0.10 education bonus applied transparently).

---

## Integration in the Pipeline

### Invocation Flow

```
HR: "explain Ahmed Raza's score"
        ↓
intent_node    → HR_EXPLAIN_SCORE
        ↓
auth_node      → HR role allowed ✓
        ↓
slot_check     → candidate_name_or_id filled ✓
        ↓
explain_node   → reads state["scored_resumes"], state["bias_report"]
                 → ExplainAgent.run(candidate_identifier, scoring_result, bias_report, batch)
        ↓
state["explanation"] = 1-2 sentence string
state["response"]    = formatted chat response
```

### State Dependencies

| State field read | Source |
|---|---|
| `state["scored_resumes"]` | Set by `scoring_node` after any scoring run |
| `state["bias_report"]` | Set by `scoring_node` (auto-bias) or `bias_node` (manual) |
| `state["slots"]["candidate_name_or_id"]` | Set by `intent_node` slot extraction |

The ExplainAgent is naturally downstream — HR first scores, then asks "why?"
The session state carries the results forward without extra DB roundtrips.

---

## Evaluation Design

Unlike Weight/Scoring agents where ground truth is numeric, explanation quality
is assessed on three dimensions:

### 1. Factual Consistency (Deterministic)
Auto-check without LLM:
- Does the explanation mention the correct fit level? (`string match`)
- Does it include a bias note when candidate was flagged? (`boolean`)
- Word count within 30–80? (`len(explanation.split())`)
- Does it mention peer rank when batch data exists? (`string match`)

### 2. LLM-as-Judge Rubric (0–5 per dimension)
Feed explanation + ground-truth scoring result to a judge LLM:

| Dimension | What it checks |
|---|---|
| Accuracy | Scores, strengths, gaps correctly reflected |
| Coverage | Skills, experience, education, bias, weights all touched |
| Conciseness | 1–2 sentences, no padding |
| Clarity | Professional English, no jargon dump |

### 3. Bias Transparency Rate
Of all explanations generated for BiasAgent-flagged candidates:
what % included a bias/fairness note? Target: **100%**.

### Running the Evaluation

```bash
python scripts/evaluation/explain/evaluate_explain_agent.py
```

Runs ExplainAgent on a sample of scored candidates (from ground-truth pairs),
scores each explanation on the rubric, reports aggregate metrics.

---

## Comparison with Other Agents

| Property | Scoring Agent | Bias Agent | Explain Agent |
|---|---|---|---|
| Primary task | Evaluate (numeric scores) | Audit (fairness gaps) | Explain (natural language) |
| Tools | 13 | 7 | 5 |
| Output | 5 section scores + fit level | Fairness score + flags | 1–2 sentence explanation |
| Temperature | 0.1 | 0.0 | 0.2 |
| Memory (ChromaDB) | Yes (scoring examples) | No | Yes (weight rationale) |
| Self-correction gate | `validate_scores` | `validate_bias_report` | `validate_explanation` |
| Invocation | Manual / auto-pipeline | Auto (batch) + manual | Manual on demand |
| XAI relevance | Medium | High | **Primary XAI agent** |
