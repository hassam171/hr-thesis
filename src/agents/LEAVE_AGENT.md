# Leave Management Agent — Architecture & Design

**File:** `src/agents/leave_agent.py`  
**Node:** `src/graph/nodes/leave_node.py`  
**Thesis:** Multi-Agent HR Recruitment System — Bahria University  
**Author:** Hassam Kafeel

---

## What It Does

The Leave Management Agent handles all leave-related conversations in natural language using a genuine **tool-calling architecture**. The LLM autonomously decides which tools to invoke, in what order, based on the user's request and what it discovers from the database.

**Supported actions:**

| Intent | Who | Agentic behaviour |
|---|---|---|
| `LEAVE_SUBMIT` | All employees | Balance check → policy validation → negotiation if blocked → submit |
| `LEAVE_CANCEL` | All employees | History lookup → ownership verify → cancel |
| `LEAVE_APPROVE` | HR / DBA | Fetch leave + employee profile → reason → approve + deduct balance |
| `LEAVE_REJECT` | HR / DBA | Fetch leave + employee profile → reason → reject |
| `LEAVE_VIEW_OWN` | All employees | Retrieve and format personal history |
| `LEAVE_VIEW_ALL` | HR / DBA | Org-wide leave overview with filters |
| `LEAVE_VIEW_EMPLOYEE` | HR / DBA | Per-employee history lookup |

---

## Why This Is a True Agent

The leave system is **not a Python dispatcher calling fixed functions**. It is a tool-calling agent where the LLM drives every decision:

### 1. LLM decides tool sequence

Python provides 11 tools. The LLM decides which ones to call and in what order. Example sequences:

```
Submit request:
  LLM → check_leave_balance(user_id, "Annual")
  LLM ← "Annual: 3 days remaining"
  LLM → validate_leave_policy(user_id, "Annual", "2026-04-10", "2026-04-11")
  LLM ← "VALID: passes all policy checks"
  LLM → submit_leave_request(user_id, "Annual", ...)
  LLM ← "SUCCESS: Leave #42 submitted"
  LLM → [final natural language response to user]

Blocked + negotiation:
  LLM → check_leave_balance(user_id, "Casual")
  LLM ← "Casual: 0 days remaining"
  LLM → check_leave_balance(user_id)          ← all types
  LLM ← "Annual:3 Casual:0 Sick:7 Emergency:2"
  LLM → [proposes: use Annual instead, or split Annual+Sick]
```

### 2. Multi-step reasoning for HR decisions

For approve/reject, the LLM gathers context before acting:

```
HR: "approve leave #5"

  LLM → get_leave_details(5)
  LLM ← "Ahmed: Annual 2026-04-10→2026-04-11, reason: family trip"
  LLM → get_employee_profile(ahmed_id)
  LLM ← "Permanent, Annual:12 remaining, 1 approved leave this year"
  LLM → approve_leave_request(5, reviewer_id)
  LLM ← "SUCCESS: approved, balance deducted"
  LLM → "Leave #5 approved. Ahmed has adequate balance (12 days) and
          minimal leave usage this year (1 approved). Recommend APPROVE."
```

### 3. Proactive team conflict awareness

```
  LLM → get_team_leaves("Engineering", "2026-04-10", "2026-04-11")
  LLM ← "2 colleagues on leave in Engineering during that period"
  LLM → [warn user: "Note: 2 team members already on leave that week"]
```

### 4. Leave negotiation and splitting

When a leave type is insufficient, the agent proposes alternatives:

```
User: "5 days casual leave"
Agent: "You only have 2 Casual days. Options:
        A) Take 2 Casual + 3 Annual (you have 8 Annual remaining)
        B) 2 Casual + 3 Sick (you have 7 Sick remaining)
        C) Reduce to 2 days Casual
        Which would you prefer?"
```

### 5. Conversational cancellation

```
User: "cancel my leave"
Agent → get_leave_history(user_id)
     ← [finds PENDING leaves]
Agent: "I found your pending Casual leave (#47, Apr 10-11).
        Shall I cancel this one?"
```

---

## Tool Definitions (11 tools)

| Tool | Purpose | Returns |
|---|---|---|
| `check_leave_balance(user_id, leave_type?)` | Remaining days, one type or all | Balance string |
| `validate_leave_policy(user_id, type, from, to)` | All 7 policy checks | "VALID: …" or "INVALID: <reason>" |
| `submit_leave_request(user_id, type, from, to, reason)` | Write to DB | "SUCCESS: Leave #N submitted" |
| `cancel_leave_request(leave_id, user_id)` | Cancel PENDING leave | "SUCCESS: …" or error |
| `get_leave_history(user_id, status_filter?)` | Employee's leave records | Formatted list |
| `get_leave_details(leave_id)` | Full record for one leave | Structured detail string |
| `get_employee_profile(employee_id)` | Status, balance, history count | Profile string |
| `get_team_leaves(department, from, to)` | Dept conflicts in date range | Conflict list |
| `get_all_leaves(status_filter?, type_filter?)` | HR: org-wide overview | Summary + list |
| `approve_leave_request(leave_id, reviewer_id, comments?)` | Approve + deduct balance | "SUCCESS: …" |
| `reject_leave_request(leave_id, reviewer_id, comments?)` | Reject (no balance change) | "SUCCESS: …" |

---

## Policy Rules (enforced via `validate_leave_policy` tool)

The policy is deterministic — the LLM cannot override it. The tool returns INVALID with the exact rule violated, and the LLM reads this and responds accordingly.

### Entitlements by Employment Status

| Status | Annual | Casual | Sick | Emergency |
|---|---|---|---|---|
| **Permanent** | 15 | 7 | 10 | 3 |
| **Contract** | 10 | 5 | 7 | 2 |
| **Probationary** | 0 (blocked) | 5 | 7 | 2 |
| **Intern** | 0 | 3 | 5 | 1 |

### Submission Rules

| Rule | Annual | Casual | Sick | Emergency |
|---|---|---|---|---|
| Min notice | 2 days | 1 day | 0 | 0 |
| Max consecutive | 15 | 3 | 7 | 3 |
| Probation blocked | ✅ | ❌ | ❌ | ❌ |

### 8-Check Policy Chain (in order)

1. Date format sanity
2. End ≥ start
3. No past dates
4. Probationary restriction
5. Minimum notice period
6. Maximum consecutive days
7. Balance sufficiency
8. Overlap with existing PENDING/APPROVED

---

## Confidence Scoring

After the tool loop, a confidence score (0.0–1.0) is computed from four signals:

| Signal | Max | What It Measures |
|---|---|---|
| S1 — Tool coverage | 0.30 | Action-appropriate tools called before acting |
| S2 — Attempts | 0.25 | Clean first-pass vs retries on validate_policy |
| S3 — Context richness | 0.25 | Distinct DB facts gathered (each tool call = +1) |
| S4 — Negotiation | 0.20 | Offered alternatives when primary request was blocked |

**Confidence bands:**

| Score | Level |
|---|---|
| ≥ 0.85 | very_high |
| ≥ 0.70 | high |
| ≥ 0.50 | medium |
| ≥ 0.30 | low |
| < 0.30 | very_low |

For non-blocked actions, S4 = 0.20 (full score — negotiation not expected when request succeeds).

---

## The Full Reasoning Flow

```
Natural language input
e.g. "I need 5 days off next week for a family trip"
     │
     ▼
┌─────────────────────────────────────────────────┐
│  INTENT AGENT (LLM)                             │
│  • Classifies: LEAVE_SUBMIT                     │
│  • Extracts: leave_type=Annual, from/to dates   │
│  • Missing: none                                │
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│  AUTH GUARD                                     │
│  • LEAVE_SUBMIT allowed for all roles → pass    │
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│  SLOT CHECK                                     │
│  • All required slots present → pass            │
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│  LEAVE NODE                                     │
│  • Builds natural-language message from slots   │
│  • Calls LeaveAgent.run(message, user_id, role) │
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│  LEAVE AGENT — Tool-Calling Loop (max 10 iter)  │
│                                                 │
│  Iter 1: check_leave_balance("Annual")          │
│  Iter 2: validate_leave_policy(...)             │
│            → VALID                              │
│  Iter 3: get_team_leaves(dept, dates)           │
│            → "2 colleagues on leave"            │
│  Iter 4: submit_leave_request(...)              │
│            → "SUCCESS: Leave #42"               │
│  Iter 5: LLM composes final response            │
│            → no more tool calls → loop ends     │
│                                                 │
│  Post-loop: compute confidence score            │
└─────────────────────────────────────────────────┘
                       │
                       ▼
              Employee sees:
              "Your Annual leave has been submitted (#42).
               Note: 2 Engineering colleagues are also on leave
               that week — your manager has been notified.
               Remaining Annual balance: 10 days."
```

---

## Comparison with Weight Assignment Agent

| Property | Weight Assignment Agent | Leave Management Agent |
|---|---|---|
| Primary task | Calibration (numerical output) | Compliance + conversational action |
| Reasoning type | LLM probabilistic (domain knowledge) | LLM + deterministic rules (policy) |
| Memory / state | ChromaDB vector store (semantic) | SQLite relational DB (transactional) |
| Decision loop | ReAct retrieve → validate (max 8 iter) | Tool-calling loop (max 10 iter) |
| Negotiation | Not applicable | ✅ Proposes alternatives on block |
| Output type | Continuous numerical weights | Natural language + DB action |
| Confidence signals | Retrieval quality + attempts | Tool coverage + context richness |
| Failure mode | Normalization fallback | Blocked with clear explanation |
| Evaluation metric | MAE, Pearson r | Correctness + reasoning quality |
| Self-learning | ✅ ChromaDB feedback loop | ✅ Every leave is persistent state |

Both agents use the same underlying LLM (llama-3.3-70b-versatile via Groq) and the same tool-calling infrastructure (`bind_tools`, `ToolMessage`, LangChain). They differ in *what they reason about* and *what their tools access*.

---

## Evaluation Design

### Category 1 — Policy Correctness (L01–L10)
Binary pass/fail. Tool-calling doesn't change the rules — the `validate_leave_policy`
tool enforces them deterministically. These tests verify the agent reads tool
responses correctly and blocks/submits appropriately.

### Category 2 — Tool-Calling Behaviour (L11–L18)
Validates the **tool sequence**, not just the outcome. A scenario passes only if
the agent called all `required_tools` in addition to producing the correct action.
This proves the agent is genuinely using its tools, not guessing.

### Category 3 — LLM Reasoning Quality (L19–L22)
For approve/reject decisions, the agent's natural language response is scored on
whether it cites specific facts (balance, history), contains a recommendation,
and correctly identifies policy violations. Each scenario has 1–2 quality checks.
Score = checks passed / checks total.

---

## Configuration

| Parameter | Value | Location |
|---|---|---|
| Model | `llama-3.3-70b-versatile` | `Config.GROQ_MODEL` |
| Temperature | 0.2 | `TEMPERATURE` in `leave_agent.py` |
| Max iterations | 10 | `MAX_TOOL_ITERATIONS` |
| Rate-limit retry | 4 attempts, parses wait time | `_is_rate_limit()` + `_extract_groq_wait_time()` |
