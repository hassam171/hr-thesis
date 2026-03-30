# Demo Prompts Guide
## Bahria University AI Center — HR Management System
**Thesis Defense Reference | Hassam Kafeel | MS Data Science**

---

## How to Use This Guide

Each section maps to a login role. Use the exact prompts below during your defense demo to reliably trigger each agent.

---

## Login Credentials (Quick Reference)

| Role | Name | PIN | Password |
|---|---|---|---|
| DBA | Hassam Kafeel | 01-249232-009 | Hassam@1 |
| HR Manager | Nadia Hussain | 01-249232-002 | Nadia@123 |
| Finance Manager | Zara Khan | 01-249232-004 | Zara@123 |
| Finance Associate | Usman Farooq | 01-249232-005 | Usman@123 |
| IT Manager | Kamran Iqbal | 01-249232-006 | Kamran@123 |
| Senior Engineer | Sana Malik | 01-249232-007 | Sana@123 |

Full credentials list: `docs/employee_credentials.pdf`

---

## Demo Flow 1 — Leave Management Agent
**Login as:** Any employee (e.g. Sana Malik — `01-249232-007` / `Sana@123`)

### Submit a leave request (multi-turn slot filling demo)
```
I want to apply for leave
```
> Agent asks: what type of leave?
```
Sick leave
```
> Agent asks: from which date?
```
5th April to 8th April
```
> Agent confirms submission

### One-shot leave request
```
Apply sick leave from 2026-04-05 to 2026-04-08, reason is fever
```

### View own leaves
```
Show my leave requests
```
```
What is my leave status?
```
```
Did my leave get approved?
```

---

## Demo Flow 2 — Finance Agent
**Login as:** Zara Khan (`01-249232-004` / `Zara@123`) or Usman Farooq

### Show all employee salaries
```
Show all employee salaries
```
```
What is everyone's salary?
```
```
Fetch the employee salary list
```

### Run payroll (current month — no month needed)
```
Run payroll
```
> Defaults to current month automatically

### Run payroll for a specific month
```
Run payroll for March 2026
```
```
Process payroll for 2026-03
```

### Payroll already processed
```
Run payroll for January 2026
```
> Shows existing record from Jan + Feb (already seeded)

### Give a salary increment
```
Give Bilal a 10% increment
```
```
Increase Nadia Hussain's salary by 15%
```
```
Give Faisal Sheikh a 12 percent raise
```
> Shows before/after table. Updates immediately in system. Reflects in NEXT payroll run.

### Check department budget
```
Show budget for Engineering
```
```
What is the remaining budget for HR?
```
```
Show all department budgets
```
```
How much budget is left?
```

---

## Demo Flow 3 — HR Pipeline Agent
**Login as:** Nadia Hussain (`01-249232-002` / `Nadia@123`)

### Assign weights to a JD
1. Upload a JD PDF using the **Attach Files** section
```
Assign weights to this JD
```
```
Analyse the JD sections
```

### Score resumes against a JD
1. Upload JD + resume PDFs
```
Score these resumes against the JD
```
```
Run resume screening with this job description
```

### View all leave requests (HR privilege)
```
Show all pending leaves
```
```
List all leave requests
```

### View specific employee's leaves
```
Show Bilal's leave history
```

---

## Demo Flow 4 — DBA Functions
**Login as:** Hassam Kafeel (`01-249232-009` / `Hassam@1`)

### Via chat
```
Show all employees
```

### Via UI (sidebar navigation)
- **Add Employee** — fill the form to create a new account
- **Manage Employees** — expand any card to see PIN, password, role, status

---

## Demo Flow 5 — Access Control (important for thesis)
**Login as:** Sana Malik (non-Finance role)

```
Show all employee salaries
```
> Agent denies: "You do not have permission for this action."

```
Run payroll for March 2026
```
> Agent denies with role explanation.

This demonstrates the **auth_node** enforcing role-based access control.

---

## Agent Architecture Talking Points

| Agent | Key Point |
|---|---|
| **Intent Agent** | LLM classifies free-text into structured intents — no hardcoded keywords |
| **Auth Node** | Role-based gate — blocks unauthorised intents before any action |
| **Slot Check Node** | Multi-turn: asks follow-up questions until all required data is provided |
| **Leave Node** | Reads/writes SQLite, sends notifications to HR on submission |
| **Finance Node** | Autonomous decisions: defaults to current month, computes net pay across all employees, bulk-processes payroll |
| **HR Pipeline Node** | Weight assignment via few-shot LLM + ChromaDB retrieval (in progress) |
| **General Node** | Freeform Q&A fallback via Ollama llama3:8b |

---

## What Happens Under the Hood (for defense questions)

**Q: How does the agent know what I want?**
The Intent Agent sends the message to `llama3:8b` via Ollama with a structured system prompt listing all intents and their slot definitions. The LLM returns JSON — no regex, no keyword matching.

**Q: What if a required field is missing?**
The Slot Check Node detects missing required slots and returns a follow-up question. The conversation continues until all slots are filled, then the domain agent executes.

**Q: How is data stored?**
SQLite database at `data/hr_system.db`. Tables: users, salary_config, payroll_records, department_budget, leave_requests, notifications, chat_messages.

**Q: How is the finance agent agentic?**
It makes autonomous decisions: defaults to current month if not specified, detects duplicate payroll runs and shows existing records instead of failing, bulk-processes all employees in one command, and immediately persists increment changes that flow into future payroll runs.

**Q: Is chat history persistent?**
Yes — every message is saved to `chat_messages` table. When you log back in, your previous conversation is restored.
