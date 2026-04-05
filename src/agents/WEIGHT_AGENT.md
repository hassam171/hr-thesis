# Weight Assignment Agent — Architecture & Design

**File:** `src/agents/weight_assign_agent.py`  
**Node:** `src/graph/nodes/hr_pipeline_node.py`  
**Thesis:** Multi-Agent HR Recruitment System — Bahria University  
**Author:** Hassam Kafeel

---

## What It Does

Given a job description (JD) text, the Weight Assignment Agent assigns five numerical weights
that control how heavily each resume section is scored during candidate evaluation:

| Section | Meaning | Range |
|---|---|---|
| `basic_info` | Contact details, location, photo | 0.5 – 1.5 |
| `skills` | Technical / domain-specific skills | 2.0 – 4.0 |
| `experience` | Years and relevance of work history | 2.0 – 5.0 |
| `education` | Degree, field, institution | 1.0 – 3.0 |
| `self_evaluation` | Soft skills, personality, culture fit | 0.5 – 1.5 |

All five weights must sum to exactly **10.0**.

---

## Architecture — True Tool-Calling Agent

The agent uses LangChain's `bind_tools()` so the **LLM decides** when to retrieve examples
and when its weights are valid — Python does not hard-code the sequence.

### Tools (2)

| Tool | Purpose | Returns |
|---|---|---|
| `retrieve_similar_jds(jd_text)` | Query ChromaDB for top-3 semantically similar annotated JDs | Formatted few-shot examples with weights + reasoning |
| `validate_weights(weights_json)` | Validate proposed JSON against Pydantic WeightSchema | "VALID: …" or "INVALID: <error>" with guidance |

### Tool-Calling Loop (max 8 iterations)

```
JD text input
     │
     ▼
SystemMessage: rubric + weight ranges + TOOL_INSTRUCTIONS
HumanMessage:  "Assign weights for this JD: [text]"
     │
     ▼ LLM iteration 1
LLM → retrieve_similar_jds(jd_text)
     │
     ▼ ToolMessage result: 3 few-shot examples from ChromaDB
     │
     ▼ LLM iteration 2
LLM → validate_weights('{"basic_info":1.0,"skills":3.5,...}')
     │
     ├─ VALID → loop exits → weights extracted from _ctx
     │
     └─ INVALID → LLM reads error, self-corrects, calls validate again
                  (repeat up to 8 total iterations)

Fallback (all iterations exhausted):
  → deterministic normalization: clamp to valid ranges, scale to sum=10.0
  → result flagged as normalized=True
```

### Why this is agentic

- The LLM **decides** to call `retrieve_similar_jds` before proposing weights
- The LLM **reads** the INVALID error message and **self-corrects** its output
- The LLM **stops** when `validate_weights` returns VALID — it does not need Python to tell it when to stop
- This is the **ReAct pattern** (Yao et al. 2022): Reason → Act → Observe → Correct

---

## Confidence Scoring

After the tool loop, a confidence score (0.0–1.0) is computed from four signals:

| Signal | Max | What It Measures |
|---|---|---|
| S1 — Retrieval quantity | 0.35 | 0 shots→0.0, 1→0.15, 2→0.25, 3→0.35 |
| S2 — Attempts penalty | 0.25 | validate_calls=1→0.25, each extra −0.05 |
| S3 — Retrieval distance | 0.25 | Proportional to 1 − avg_dist / threshold |
| S4 — Contextual cohesion | 0.15 | Domain + seniority agreement among few-shots |

**Confidence bands:**

| Score | Level |
|---|---|
| ≥ 0.85 | very_high |
| ≥ 0.70 | high |
| ≥ 0.50 | medium |
| ≥ 0.30 | low |
| < 0.30 | very_low |

---

## Normalization Fallback

If the tool loop exhausts all 8 iterations without a valid result:

1. Take the LLM's last raw output (even if invalid)
2. Clamp each section to its valid range (e.g. `skills` → [2.0, 4.0])
3. Compute `headroom = 10.0 − sum(clamped)`
4. Redistribute headroom proportionally across sections that have room to grow
5. Return result with `normalized=True` flag

This guarantees the agent always returns a usable result, with low confidence signalling the fallback was used.

---

## Human Feedback Loop (Long-Term Memory)

When an HR user corrects the agent's weights via the UI:

```
HR corrects weights
       ↓
weight_feedback table (SQLite) — permanent record
       ↓
flush_weight_feedback(db, chroma)
       ↓
ChromaDB ← add_feedback_document(jd_text, corrected_weights, human_validated=True)
       ↓
Next agent.run() retrieves this as a few-shot example
  — human_validated=True means it is treated as high-trust calibration
```

The agent **learns from its mistakes over time** without any fine-tuning. Each HR correction becomes a permanent example in the vector store that influences all future weight assignments for similar JDs.

---

## Configuration

| Parameter | Value | Location |
|---|---|---|
| Model | `llama-3.3-70b-versatile` | `Config.GROQ_MODEL` |
| Temperature | 0.0 (deterministic) | `TEMPERATURE` in agent |
| Max tool iterations | 8 | `MAX_TOOL_ITERATIONS` |
| Relevance threshold | 1.1 (L2 distance) | `Config.RELEVANCE_THRESHOLD` |
| Rate-limit retry | 4 attempts, parses wait time | `_is_rate_limit()` |

---

## Policy Rules

- **Weight ranges**: each section has a min and max (see table above)
- **Sum constraint**: all five weights must sum to exactly 10.0
- **Validation**: enforced by `WeightSchema` (Pydantic) — the `validate_weights` tool calls this
- **No hallucinated sections**: the schema rejects any key not in the five defined sections

---

## Evaluation Summary

Evaluated on 20 held-out JDs (5 domains × 3 seniority levels):

| Metric | Few-Shot (RAG) | Zero-Shot (no retrieval) |
|---|---|---|
| Overall MAE | *see latest eval JSON* | *see latest eval JSON* |
| Pearson r | *see latest eval JSON* | *see latest eval JSON* |
| Failure rate | *see latest eval JSON* | Higher (no format anchoring) |

Key findings:
- Few-shot retrieval reduces MAE vs zero-shot — RAG is load-bearing, not optional
- Domain-matched few-shots outperform cross-domain retrieval
- Senior-level JDs show higher error (more degrees of freedom in experience weight)
- Human feedback loop improves future predictions on similar JDs

Full evaluation report: `evaluations/weight_assignment/thesis_figures/evaluation_report.pdf`

---

## Comparison with Leave Management Agent

| Property | Weight Assignment Agent | Leave Management Agent |
|---|---|---|
| Primary task | Calibration (continuous numerical output) | Compliance + conversational action |
| Reasoning type | Probabilistic — domain knowledge from examples | Probabilistic + deterministic policy rules |
| Memory | ChromaDB vector store (semantic similarity) | SQLite relational DB (transactional state) |
| Tool loop | max 8 iterations | max 10 iterations |
| Negotiation | Not applicable | ✅ Proposes alternatives on block |
| Confidence signals | Retrieval quality + attempts + distance + cohesion | Tool coverage + attempts + context richness + negotiation |
| Self-learning | ✅ ChromaDB feedback loop (human-validated) | ✅ Every leave/approval is permanent state |
| Failure mode | Normalization fallback (always returns a result) | Blocked with explanation + alternatives |
