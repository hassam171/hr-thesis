# Finance Agent — Architecture & Design

**File:** `src/agents/finance_agent.py`  
**Node:** `src/graph/nodes/finance_node.py`  
**Thesis:** Multi-Agent HR Recruitment System — Bahria University  
**Author:** Hassam Kafeel

---

## What It Does

The Finance Agent handles all payroll and financial conversations in natural language using a genuine **tool-calling architecture**. The LLM autonomously decides which tools to invoke, in what order, based on the user's request and what it discovers from the database.

**Supported operations:**

| Intent | Who | Agentic behaviour |
|---|---|---|
| `FINANCE_SALARY` | Finance / DBA | Look up one employee's salary breakdown |
| `FINANCE_PAYROLL` | Finance / DBA | View history → run payroll for a month |
| `FINANCE_INCREMENT` | DBA | Look up current salary → apply increment → show before/after |
| `FINANCE_BUDGET` | Finance / DBA | Department budget vs actual cost → flags over-budget depts |
| General finance Q&A | Finance / DBA | Salary overview, processed months, dept summaries |

---

## Why This Is a True Agent

The finance system is **not a Python dispatcher calling fixed functions**. The LLM drives every decision through a tool-calling loop.

### 1. LLM decides tool sequence

Python provides 7 tools. The LLM decides which ones to call and in what order. Example sequences:

```
Run payroll:
  LLM → get_processed_months()
  LLM ← "Processed: 2026-01, 2026-02, 2026-03"
  LLM → get_budget_status()
  LLM ← "Engineering: 3.2M budget, 2.1M used (66%)  ..."
  LLM → run_payroll("2026-04")
  LLM ← "Payroll processed: 25 employees, total Rs 3,485,000"
  LLM → [final natural language response]

Salary increment:
  LLM → get_employee_salary("Faisal Sheikh")
  LLM ← "Current salary: Rs 280,000 | Grade: Senior"
  LLM → give_increment("Faisal Sheikh", 10.0)
  LLM ← "Increment applied: Rs 280,000 → Rs 308,000 (+Rs 28,000)"
  LLM → [response with before/after breakdown]

Budget check:
  LLM → get_budget_status("Admin")
  LLM ← "Admin dept: Budget Rs 700,000 | Monthly cost Rs 295,000 | OVER BUDGET"
  LLM → [response flagging the over-budget situation]
```

### 2. No hardcoded routing

The finance node does not decide which tool to call. It passes the user message to the agent, and the agent drives everything. The node is a thin wrapper:

```python
result = get_finance_agent().run(message, user_id, user_role)
```

### 3. Context accumulation

The agent tracks what it has already read in `_ctx`:
- `tools_called` — list of tools invoked this turn
- `action_taken` — "payroll_run", "increment_applied", "viewed", etc.
- `analysis_done` — True if budget/months checked before a write operation
- `context_items` — count of data-gathering calls (used for confidence scoring)

This lets the confidence scorer reward agents that read before acting.

---

## Tool Definitions (7 tools)

| Tool | Purpose | Parameters |
|---|---|---|
| `get_employee_salary` | Salary breakdown for one employee | `name_or_pin: str` |
| `get_all_salaries` | Salary table, optionally filtered by department | `department: str = ""` |
| `get_processed_months` | List months where payroll has been run | — |
| `get_payroll_history` | Full payroll record for a specific month | `month: str` (YYYY-MM) |
| `run_payroll` | Process payroll for a new month | `month: str` (YYYY-MM) |
| `give_increment` | Apply percentage increment to one employee | `name_or_pin: str`, `increment_percent: float` |
| `get_budget_status` | Department budget vs actual monthly cost | `department: str = ""` |

**Note on name/PIN resolution:** Groq's llama-3.3-70b has a known bug generating
XML-format tool calls for standalone string-parameter tools (e.g. `find_employee`).
To avoid this, employee lookup is merged directly into `get_employee_salary` and
`give_increment` via a shared `_resolve_employee()` closure. This eliminates the
problematic standalone tool while keeping the agentic flow intact.

---

## Confidence Scoring

After the tool loop, a `0.0–1.0` confidence score is computed from four signals:

| Signal | Weight | Description |
|---|---|---|
| **S1** Tool coverage | 0.30 | Read tools (`get_employee_salary`, `get_all_salaries`, `get_budget_status`, `get_payroll_history`, `get_processed_months`) called before acting |
| **S2** Iteration count | 0.25 | More tool iterations → more thorough reasoning |
| **S3** Context richness | 0.25 | Count of data-gathering calls ÷ 3, capped at 1.0 |
| **S4** Analysis depth | 0.20 | `analysis_done` = True (checked budget/months before write) |

**Confidence levels:**

| Score | Level |
|---|---|
| ≥ 0.80 | `high` |
| ≥ 0.60 | `medium` |
| ≥ 0.40 | `low` |
| < 0.40 | `very_low` |

For DBA and Finance roles, the confidence level is appended to the response as a footer badge.

---

## Rate-Limit and Error Handling

The agent handles two types of transient Groq errors:

### Rate limit (429)
```python
def _is_rate_limit(exc): ...
def _extract_groq_wait_time(exc): ...  # parses "Please try again in Xs"
```
- Retries up to 4 times with the extracted wait time
- Falls through to raise if all retries exhausted

### Tool format error (400)
```python
def _is_tool_format_error(exc): ...
```
- Groq occasionally generates `<function=tool_name {args}>` (XML) instead of JSON tool calls
- On detection: resets message history to just `[system, user]` and retries with tools
- After 2 format-error retries: calls the LLM **without tools** for a best-effort response
- Logs a warning so the error is traceable

---

## The Full Reasoning Flow

```
run(message, user_id, user_role)
  │
  ├── Build system prompt (role-aware tool instructions)
  ├── Build user message (natural language)
  ├── Bind 7 tools to LLM (bind_tools)
  │
  └── Tool loop (max 8 iterations):
        │
        ├── LLM.invoke(messages)
        │     ├── Rate-limit retry  (up to 4x, wait extracted from error)
        │     └── Format-error retry (up to 2x, message reset)
        │
        ├── If tool calls in response:
        │     ├── Execute each tool
        │     ├── Append ToolMessage to messages
        │     └── Continue loop
        │
        └── If no tool calls:
              └── Exit loop → compute confidence → return FinanceAgentResult
```

---

## Comparison with Leave Management Agent

| Aspect | Leave Agent | Finance Agent |
|---|---|---|
| Tools | 11 | 7 |
| Max iterations | 10 | 8 |
| Write operations | submit, cancel, approve, reject | run_payroll, give_increment |
| Pre-write guard | balance check + policy validate | budget check + months check |
| Negotiation | Yes (offers alternatives) | No |
| Confidence signals | S1-S4 (same structure) | S1-S4 (same structure) |
| Groq format-error fix | Merged lookup into action tools | Merged lookup into action tools |

---

## Evaluation Design

15 scenarios across 3 categories:

**Category 1 — DB Action Correctness (F01–F06)**
Tests that the agent retrieves accurate data and performs correct write operations.

**Category 2 — Tool-Calling Behaviour (F07–F12)**
Validates that the agent uses the correct tool sequence:
- Checks processed months before running payroll
- Checks budget before running payroll
- Checks salary before applying increment
- Blocks duplicate payroll for the same month
- Dept filter works in salary/budget tools

**Category 3 — Reasoning Quality (F13–F15)**
Validates that the LLM response contains meaningful content:
- Budget response flags over-budget departments
- Payroll response includes employee count and total amount
- Increment response shows before/after salary comparison

---

## Configuration

| Setting | Value | Notes |
|---|---|---|
| `MAX_TOOL_ITERATIONS` | 8 | Higher than needed for most tasks; gives room for complex reasoning |
| `TEMPERATURE` | 0.1 | Near-deterministic; finance data should not vary |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Configured in `src/utils/config.py` |
| Rate-limit retries | 4 | With extracted wait time |
| Format-error retries | 2 | With message reset; falls back to no-tools mode |
