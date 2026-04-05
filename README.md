# Modular Multi-Agent System for End-to-End Automated Recruitment and HR Management

**MS Data Science Thesis — Bahria University Islamabad**  
**Author:** Hassam Kafeel  
**Supervisor:** Dr. Sumaira Kausar

---

## Overview

A modular, LangGraph-based multi-agent system for the Bahria University AI Center HR Management System. The system handles automated JD weight assignment, leave management, payroll/finance operations, and conversational HR assistance — all through a natural-language chat interface.

Every core agent uses **LangChain tool-calling** (`bind_tools`): the LLM autonomously decides which tools to invoke, reads the results, reasons about them, and either acts or self-corrects. This is the ReAct pattern (Yao et al. 2022) applied to enterprise HR workflows.

---

## Architecture

```
User (Streamlit UI)
        │
        ▼
   Intent Node  ← LLM classifies message + extracts slots
        │
   Auth Node    ← role-based permission check
        │
   Slot Check   ← multi-turn slot filling if anything is missing
        │
        Router
   /     |      \       \
Leave   HR    Finance  General
Agent  Pipeline Agent    Node
```

All agents share a single `AgentState` flowing through the LangGraph `StateGraph`.  
Each message goes through the full pipeline — intent → auth → slot check → domain agent — every time.

---

## Agents

### Built and Operational

| Agent | File | Tools | Description |
|---|---|---|---|
| **Intent Agent** | `src/agents/intent_agent.py` | — | LLM classifies every message into a structured intent + extracts slots. Handles relative dates, ambiguous phrasing, multi-intent messages. |
| **Leave Management Agent** | `src/agents/leave_agent.py` | 11 | Full tool-calling agent: checks balance, validates 7-rule policy, submits, cancels, approves/rejects, negotiates alternatives, warns about team conflicts. |
| **Finance Agent** | `src/agents/finance_agent.py` | 7 | Salary overview, payroll history, run payroll, salary increments, department budget tracking. Flags over-budget departments automatically. |
| **Resume Extractor Agent** | `src/agents/resume_extractor_agent.py` | 7 | Extracts 5-section structured data from PDF/DOCX/TXT resumes. Detects employment gaps, anomalies, normalises skills, scores completeness, stores JSON + DB row. |
| **Weight Assignment Agent** | `src/agents/weight_assign_agent.py` | 2 | Tool-calling RAG agent: retrieves similar JDs from ChromaDB, proposes weights, self-corrects via validate loop. Confidence scoring + normalization fallback. Human feedback loop. |
| **Auth Node** | `src/graph/nodes/auth_node.py` | — | Role-based access control for all intents. Blocks unauthorized actions before any agent executes. |
| **General Node** | `src/graph/nodes/general_node.py` | — | Freeform Q&A, greetings, help, system information. Detects topic switches mid-conversation. |

### Planned

| Agent | Status |
|---|---|
| Resume Scoring Agent | Planned — scores sections against JD weights |
| Candidate Ranking Agent | Planned — ranks N candidates for one JD |
| Bias Detection Agent | Planned — flags demographic signals in scoring |

---

## Agent Deep-Dives

- **Weight Assignment Agent** → [`src/agents/WEIGHT_AGENT.md`](src/agents/WEIGHT_AGENT.md)
- **Leave Management Agent** → [`src/agents/LEAVE_AGENT.md`](src/agents/LEAVE_AGENT.md)
- **Finance Agent** → [`src/agents/FINANCE_AGENT.md`](src/agents/FINANCE_AGENT.md)
- **Resume Extractor Agent** → [`src/agents/RESUME_EXTRACTOR_AGENT.md`](src/agents/RESUME_EXTRACTOR_AGENT.md)

---

## Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| Orchestration | LangGraph |
| LLM | llama-3.3-70b-versatile via Groq (cloud) |
| Tool calling | LangChain `bind_tools` + `@tool` |
| Database | SQLite (WAL mode) |
| Vector Store | ChromaDB |
| Embeddings | sentence-transformers |
| Auth | bcrypt |
| Validation | Pydantic v2 |

---

## Project Structure

```
app/                        Streamlit UI
  pages/                    Login, Chat, HR Dashboard, Leave, DBA, Finance
  main.py                   Entry point, LLM health check on startup

src/
  agents/                   Domain agents (tool-calling)
    intent_agent.py         Message classification + slot extraction
    leave_agent.py          Leave management (11 tools, confidence scoring)
    finance_agent.py            Finance & payroll (7 tools, confidence scoring)
    resume_extractor_agent.py   Resume extraction (7 tools, completeness scoring, anomaly detection)
    weight_assign_agent.py      JD weight assignment (2 tools, RAG, feedback loop)
    LEAVE_AGENT.md              Leave agent architecture documentation
    FINANCE_AGENT.md            Finance agent architecture documentation
    WEIGHT_AGENT.md             Weight agent architecture documentation
    RESUME_EXTRACTOR_AGENT.md   Resume extractor agent architecture + schema
  db/
    database.py             DatabaseManager — all SQLite operations
    models.py               Schema DDL + policy constants (leave entitlements, policies)
  graph/
    main_graph.py           LangGraph StateGraph orchestrator
    state.py                Shared AgentState TypedDict
    permissions.py          Intent enum + role permissions + slot schemas
    nodes/                  One file per graph node (leave, resume, finance, hr_pipeline, general, auth, intent, slot_check)
  llm/
    groq_client.py          Groq LLM wrapper + ping_llm() health check
  prompts/                  YAML system prompts
  schemas/                  Pydantic output schemas
  utils/                    Config, logger, prompt loader
  vector_store/             ChromaDB manager + few-shot retrieval

scripts/
  setup/
    seed_finance_data.py      Seed 25 employees, salaries, budgets, payroll history
    create_embeddings.py      Build ChromaDB vector store from JD dataset
    extract_all_resumes.py    Batch extract all 361 dataset resumes (--limit, --domain, --force)
    test_config.py            Verify environment and DB connectivity
  tools/
    generate_credentials_doc.py   Export employee credentials to PDF + DOCX
    generate_finance_doc.py       Export salary/budget/payroll overview to PDF + DOCX
    run_weight_agent.py           Interactive CLI for weight assignment
    visualize_weight_result.py    Quick weight result plotter
  evaluation/
    run_all_evaluations.py        Master runner (--agent leave|finance|weight|resume|all)
    leave_management/
      evaluate_leave_agent.py     22-scenario evaluation (isolated test DB)
      visualize_results.py        Thesis figures: pass/fail, policy coverage, summary
      generate_report.py          PDF evaluation report
    finance/
      evaluate_finance_agent.py   15-scenario evaluation (isolated test DB)
      visualize_results.py        Thesis figures: pass/fail, tool coverage, summary
      generate_report.py          PDF evaluation report
    weight_assignment/
      evaluate_weight_agent.py    20-JD evaluation (few-shot + zero-shot ablation)
      evaluate_consistency.py     Output consistency test (same JD × N runs)
      evaluate_unseen_jds.py      Real-world LinkedIn JD validation
      visualize_results.py        Thesis figures (Fig 1–13)
      generate_report.py          PDF evaluation report
    resume_extraction/
      evaluate_resume_extractor.py  Score extracted JSONs vs annotated ground truth (60 resumes)
      visualize_results.py          Thesis figures: field F1, entity recall, completeness
      generate_report.py            PDF evaluation report

evaluations/
  leave_management/         Leave agent results + thesis_figures/
  finance/                  Finance agent results + thesis_figures/
  weight_assignment/        Weight agent results + thesis_figures/
  resume_extraction/        Resume extractor results + thesis_figures/

data/
  extracted_resumes/        Structured JSON output from resume extractor
    Finance CVs/            Mirrors source folder structure
    HR CVs/
    it/
    index.json              Flat index of all extracted candidates

docs/
  employee_credentials.pdf  All 25 employees — PIN, password, role, department
  employee_credentials.docx Same as above in Word format
  finance_overview.pdf      Salary table, department budgets, payroll history
  finance_overview.docx     Same as above in Word format

data/
  hr_system.db              SQLite production database (25 employees)
  vector_db/                ChromaDB persistent store
  datasets/                 JD datasets (few-shot training + test sets)
```

---

## Setup

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set environment variables (.env file)
GROQ_API_KEY=your_groq_key_here

# 4. Seed database (25 employees, salaries, budgets, payroll Jan-Mar 2026)
python scripts/setup/seed_finance_data.py

# 5. Build ChromaDB vector store
python scripts/setup/create_embeddings.py

# 6. Run the app
streamlit run app/main.py
```

---

## Database Schema

| Table | Purpose |
|---|---|
| `users` | All 25 employees — role, designation, department, employment status (Permanent/Probationary/Contract/Intern) |
| `leave_requests` | Submissions + HR decisions (PENDING/APPROVED/REJECTED/CANCELLED) |
| `leave_balance` | Per-employee leave entitlements by type (Annual/Casual/Sick/Emergency) |
| `notifications` | In-app alerts (leave submitted/approved/rejected) |
| `salary_config` | Current salary per employee |
| `payroll_records` | Processed monthly payroll history (Jan–Mar 2026 seeded) |
| `department_budget` | Annual budget allocations — Engineering 3.2M, HR 1.5M, Finance 1.3M, IT 1.2M, Admin 700K |
| `weight_feedback` | HR-corrected weight assignments → fed back to ChromaDB |
| `chat_messages` | Persistent chat history per user |

---

## Employees

25 employees across 5 departments (Engineering, HR, Finance, IT, Admin).  
PIN format: `01-249232-NNN` (NNN = 001–025).  
Default password: `FirstName@123`.  
Roles: DBA, HR, Finance, IT, Other.  
Employment statuses: Permanent, Probationary, Contract, Intern.

Generate the credentials reference sheet:
```bash
python scripts/tools/generate_credentials_doc.py   # → docs/employee_credentials.pdf
```

---

## Evaluation

Each agent is evaluated independently. Run one agent per day to stay within the Groq 100k TPD limit.

### Leave Management Agent
- **22 scenarios** across 3 categories
- Category 1 (L01–L10): Policy correctness — balance, notice, probation, max days, overlap
- Category 2 (L11–L18): Tool-calling behaviour — correct tool sequence, HR approval flow, cancellation, role guards
- Category 3 (L19–L22): LLM reasoning quality for approve/reject decisions
- Uses an isolated temporary SQLite DB — never touches production

```bash
python scripts/evaluation/run_all_evaluations.py --agent leave
# or step by step:
python scripts/evaluation/leave_management/evaluate_leave_agent.py
python scripts/evaluation/leave_management/visualize_results.py
python scripts/evaluation/leave_management/generate_report.py
```

### Finance Agent
- **15 scenarios** across 3 categories
- Category 1 (F01–F06): DB action correctness — salary lookup, budget, payroll, increment
- Category 2 (F07–F12): Tool-calling behaviour — correct sequencing, duplicate payroll blocked, dept filter
- Category 3 (F13–F15): LLM reasoning quality — budget warnings, payroll totals, increment before/after
- Uses an isolated temporary SQLite DB — never touches production

```bash
python scripts/evaluation/run_all_evaluations.py --agent finance
# or step by step:
python scripts/evaluation/finance/evaluate_finance_agent.py
python scripts/evaluation/finance/visualize_results.py
python scripts/evaluation/finance/generate_report.py
```

### Weight Assignment Agent
- **20 test JDs** × 5 domains × 3 seniority levels
- Metrics: MAE, Mean Error (bias direction), Pearson r per section
- Ablation: few-shot RAG vs zero-shot (no retrieval)
- Consistency: same JD × 3 runs to measure output variance
- Unseen validation: 3 real LinkedIn JDs (out-of-distribution domains)
- **Requires local Ollama** (high token count — exceeds Groq 100k TPD in single session)

```bash
python scripts/evaluation/run_all_evaluations.py --agent weight --skip-consistency
```

### Resume Extractor Agent
- **60 annotated resumes** — 20 Finance CVs, 20 HR CVs, 20 IT CVs (stratified by domain)
- Ground truth annotated manually in `docs/resume_annotation_template.xlsx`
- 7 metric categories:
  - Scalar field F1 (name, email, phone, linkedin, github — exact match)
  - List token F1 (skills — normalised set overlap)
  - Entity recall (degrees by institution+degree, jobs by company+title, certifications)
  - Section routing accuracy (certifications → education, projects → experience)
  - Anomaly detection F1 (gaps, date inconsistencies, short tenures)
  - Completeness MAE (predicted vs annotated 0–100 score)
  - Completeness Pearson r (ranking correlation)
- Runs in **score-only mode by default** (no LLM calls — just scores existing JSON extractions)
- Pass `--resume-run` to run extraction + scoring together

```bash
# Score-only (after extraction is done and ground truth is ready)
python scripts/evaluation/run_all_evaluations.py --agent resume

# Run extraction then score
python scripts/evaluation/run_all_evaluations.py --agent resume --resume-run

# Or step by step:
python scripts/evaluation/resume_extraction/evaluate_resume_extractor.py --no-run
python scripts/evaluation/resume_extraction/visualize_results.py
python scripts/evaluation/resume_extraction/generate_report.py
```

---

## Finance Overview

Generate a finance snapshot document:
```bash
python scripts/tools/generate_finance_doc.py   # → docs/finance_overview.pdf
```

Contains:
- Full salary table (all 25 employees)
- Department budget allocations vs actual monthly cost
- Payroll processing history (Jan–Mar 2026)

---

## What Remains

- [x] Resume extractor agent — built (`src/agents/resume_extractor_agent.py`)
- [x] Resume extractor evaluation script — built (`scripts/evaluation/resume_extraction/evaluate_resume_extractor.py`)
- [x] OCR fallback in document parser — PyMuPDF → Tesseract when text layer < 100 chars
- [ ] Annotate 60 ground-truth resumes (`docs/resume_annotation_template.xlsx`) and run eval
- [ ] Resume scoring agent — score each section against JD weights from weight agent
- [ ] Candidate ranking agent — rank N candidates for one JD
- [ ] Bias detection agent — flag demographic signals in scoring
- [ ] Expense claims module — Finance agent extension
