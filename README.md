# Modular Multi-Agent System for End-to-End Automated Recruitment and HR Management

**MS Data Science Thesis — Bahria University Islamabad**  
**Author:** Hassam Kafeel  
**Supervisor:** Dr. Sumaira Kausar

---

## Overview

A fully agentic, LangGraph-based multi-agent system for the Bahria University AI Centre HR Management System. The system automates the complete HR recruitment pipeline — JD weight assignment, resume scoring, bias detection, and score explanation — alongside leave management, payroll/finance operations, and conversational HR assistance. All through a single natural-language chat interface.

Every core agent uses the **ReAct pattern** (Yao et al. 2022): the LLM reasons about what tools to call, observes results, and self-corrects through mandatory validation gates before delivering output. No hardcoded decision trees — the LLM drives all reasoning.

---

## Architecture

```
User (Streamlit Chat UI)
         │
         ▼
   intent_node          ← LLM classifies message + extracts slots
         │
   auth_node            ← role-based permission check (DBA/HR/Finance/IT/Other)
         │
   slot_check_node      ← asks follow-up if required slots are missing
         │
         Router (conditional edges)
         │
   ┌─────┼──────────────────────────────────────────┐
   │     │                                          │
leave  scoring_node ──(auto-chain)──► bias_node    finance_node
_node       │                                          │
       explain_node                              general_node
       hr_pipeline_node                         resume_node
       bias_node (standalone)
```

All agents share a single `AgentState` dict flowing through the LangGraph `StateGraph`.  
Each message goes: intent → auth → slot check → domain agent → `state["response"]` → UI.

---

## Agents

### HR Recruitment Pipeline

| Agent | File | Tools | Intent(s) | Status |
|---|---|---|---|---|
| **Weight Assignment Agent** | `src/agents/weight_assign_agent.py` | 2 | `HR_JD_WEIGHT_ASSIGN` | ✅ Built + evaluated |
| **Resume Extractor Agent** | `src/agents/resume_extractor_agent.py` | 7 | `HR_EXTRACT_RESUME` | ✅ Built + evaluated |
| **Resume Scoring Agent** | `src/agents/resume_scoring_agent.py` | 13 | `HR_SCORE_WITH_JD`, `HR_SCORE_WITHOUT_JD` | ✅ Built + eval scripts ready |
| **Bias Detection Agent** | `src/agents/bias_agent.py` | 7 | `HR_BIAS_CHECK` + auto-chain | ✅ Built, 24-resume test set |
| **Score Explanation Agent** | `src/agents/explain_agent.py` | 5 | `HR_EXPLAIN_SCORE` | ✅ Built |

### HR Operations

| Agent | File | Tools | Intent(s) | Status |
|---|---|---|---|---|
| **Leave Management Agent** | `src/agents/leave_agent.py` | 11 | `LEAVE_*` (7 intents) | ✅ Built + evaluated |
| **Finance Agent** | `src/agents/finance_agent.py` | 7 | `FINANCE_*` (4 intents) | ✅ Built + evaluated |
| **Intent Agent** | `src/agents/intent_agent.py` | — | All | ✅ Built |
| **General Node** | `src/graph/nodes/general_node.py` | — | `GENERAL_QUERY` | ✅ Built |

---

## Recruitment Pipeline — End-to-End Flow

```
HR uploads JD
    ↓
Weight Assignment Agent (HR_JD_WEIGHT_ASSIGN)
  → retrieves similar JDs from ChromaDB (RAG)
  → proposes weights for 5 sections summing to 10.0
  → validate_weights gate → stores weights in ChromaDB
    ↓
HR uploads 6 resumes + same JD
    ↓
Resume Scoring Agent (HR_SCORE_WITH_JD)
  → parses each resume (PDF/DOCX/TXT)
  → loads JD weights from ChromaDB
  → retrieves few-shot scoring examples from ChromaDB
  → scores 5 sections per resume (each with internal LLM call)
  → validate_scores gate → stores results in DB
    ↓  (auto-chain on batch ≥ 2)
Bias Detection Agent
  → detect_prestige_bias (tier_1 vs tier_2/3 gap)
  → detect_company_prestige_bias (Google vs local firm)
  → detect_gender_bias (name-inferred, Pakistani lookup)
  → flag_suspicious_rankings
  → compute_fairness_score (0-100)
  → validate_bias_report gate
    ↓
HR receives: ranked candidates table + bias audit in one response

HR: "explain Ahmed's score"
    ↓
Score Explanation Agent (HR_EXPLAIN_SCORE)
  → fetches scoring result from DB / session
  → loads JD weight rationale from ChromaDB
  → checks bias flags for this candidate
  → compares to batch peers
  → validate_explanation gate → 1-2 sentence XAI summary
```

---

## What Makes It Agentic

| Criterion | Implementation |
|---|---|
| ReAct pattern (Reason → Act → Observe → Self-Correct) | All 5 HR agents use `bind_tools()` loop |
| LLM decides which tools to call | No hardcoded tool sequences |
| Self-correction gates | `validate_weights`, `validate_scores`, `validate_bias_report`, `validate_explanation` |
| RAG / long-term memory | ChromaDB: JD weights + scoring examples retrieved per request |
| Human feedback loop | HR corrections → DB + ChromaDB → next run improves |
| Multi-agent orchestration | scoring_node auto-chains BiasAgent on batch ≥ 2 |
| LangGraph state machine | Shared `AgentState` flows through all nodes |
| Role-based access control | Every intent gated by auth_node before any agent executes |

---

## Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| Orchestration | LangGraph (StateGraph) |
| LLM | `llama-3.3-70b-versatile` via Groq API |
| Tool calling | LangChain `bind_tools()` + `@tool` |
| Database | SQLite (WAL mode, isolated test DBs for evaluation) |
| Vector Store | ChromaDB (persistent, L2 distance) |
| Embeddings | `all-MiniLM-L6-v2` via sentence-transformers |
| Document parsing | pdfplumber, python-docx, PyMuPDF (OCR fallback via Tesseract) |
| Auth | bcrypt |
| Validation | Pydantic v2 |

---

## Project Structure

```
app/
  main.py                     Streamlit entry point + LLM health check
  pages/                      Login, Chat, HR Dashboard, Leave, DBA, Finance

src/
  agents/
    intent_agent.py           Message classifier + slot extractor
    leave_agent.py            Leave management — 11 tools, 7 intents
    finance_agent.py          Finance & payroll — 7 tools, 4 intents
    resume_extractor_agent.py Resume extraction — 7 tools, completeness + anomaly detection
    weight_assign_agent.py    JD weight assignment — 2 tools, RAG, feedback loop
    resume_scoring_agent.py   Resume scoring — 13 tools, validate_scores gate, zero-shot ablation
    bias_agent.py             Bias detection — 7 tools, 3 bias signals, fairness 0-100
    explain_agent.py          Score explanation — 5 tools, XAI, 1-2 sentence output
    WEIGHT_AGENT.md           Architecture deep-dive
    LEAVE_AGENT.md            Architecture deep-dive
    FINANCE_AGENT.md          Architecture deep-dive
    RESUME_EXTRACTOR_AGENT.md Architecture deep-dive
    SCORING_AGENT.md          Architecture deep-dive
    BIAS_AGENT.md             Architecture deep-dive
    EXPLAIN_AGENT.md          Architecture deep-dive
  db/
    database.py               DatabaseManager — all SQLite CRUD
    models.py                 Schema DDL + leave policy constants
  graph/
    main_graph.py             LangGraph StateGraph — all nodes + routing
    state.py                  AgentState TypedDict (shared across all nodes)
    permissions.py            Intent enum + PERMISSIONS dict + SLOT_SCHEMAS
    nodes/
      intent_node.py          LLM intent classification + slot extraction
      auth_node.py            Role-based access control
      slot_check_node.py      Multi-turn slot filling
      leave_node.py           LEAVE_* → LeaveAgent
      resume_node.py          HR_EXTRACT_RESUME → ResumeExtractorAgent
      scoring_node.py         HR_SCORE_* → ResumeScoringAgent + auto-chain BiasAgent
      bias_node.py            HR_BIAS_CHECK → BiasAgent (standalone)
      explain_node.py         HR_EXPLAIN_SCORE → ExplainAgent
      hr_pipeline_node.py     HR_JD_WEIGHT_ASSIGN + HR_RANK_*
      finance_node.py         FINANCE_* → FinanceAgent
      general_node.py         GENERAL_QUERY / UNKNOWN
  llm/
    groq_client.py            Groq LLM wrapper + ping_llm() health check
  vector_store/
    chroma_manager.py         ChromaDB manager — collections, upsert, query
  utils/
    config.py                 Config dataclass (env vars, paths, thresholds)
    logger.py                 Structured logging setup

scripts/
  setup/
    seed_finance_data.py      Seed 25 employees, salaries, budgets, payroll
    create_embeddings.py      Build ChromaDB jd_few_shot_weights collection
    extract_all_resumes.py    Batch-extract all resumes (--limit, --domain, --force)
    test_config.py            Verify env + DB connectivity
  tools/
    seed_scoring_examples.py  Seed ChromaDB scoring_examples (15 ground-truth pairs)
    generate_credentials_doc.py  Export employee credentials → PDF + DOCX
    generate_finance_doc.py   Export salary/budget/payroll → PDF + DOCX
  evaluation/
    run_all_evaluations.py    Master runner
    leave_management/         22-scenario leave eval
    finance/                  15-scenario finance eval
    weight_assignment/        20-JD weight eval (few-shot + zero-shot ablation)
    resume_extraction/        60-resume extractor eval
    scoring/                  ~51 held-out scoring pairs eval (few-shot + zero-shot)
    bias/                     12-pair induced-bias evaluation
    explain/                  Qualitative explain agent evaluation

data/
  hr_system.db                SQLite production database (25 employees)
  vector_db/                  ChromaDB persistent store
  datasets/
    job_descriptions/         JD datasets (few-shot + test sets)
    resumes/
      bias_test/              24 resumes (12 pairs) for bias evaluation
  ground_truth/
    scoring/
      scoring_few_shot.jsonl  15 seed pairs → ChromaDB (training)
      scoring_gt.jsonl        66 annotated pairs (evaluation)
  university_tiers.json       Pakistani + international university tier database

evaluations/
  leave_management/           Results + thesis_figures/
  finance/                    Results + thesis_figures/
  weight_assignment/          Results + thesis_figures/
  resume_extraction/          Results + thesis_figures/
  scoring/                    Results + thesis_figures/
  bias/                       Results
  explain/                    Results

docs/
  employee_credentials.pdf    All 25 employees — PIN, password, role
  finance_overview.pdf        Salary table, budgets, payroll history
```

---

## Setup

```bash
# 1. Clone and create virtual environment
git clone https://github.com/adnan10tc39/HR-Processes-Automation.git
cd HR-Processes-Automation
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set environment variables
echo GROQ_API_KEY=your_groq_key_here > .env

# 4. Seed database (25 employees, salaries, budgets, payroll Jan-Mar 2026)
python scripts/setup/seed_finance_data.py

# 5. Build ChromaDB vector store (JD weights few-shot)
python scripts/setup/create_embeddings.py

# 6. Seed scoring examples into ChromaDB (15 ground-truth pairs)
python scripts/tools/seed_scoring_examples.py --clear

# 7. Run the app
streamlit run app/main.py
```

**Default credentials:**  
PIN format: `01-249232-NNN` (001–025) | Password: `FirstName@123`  
Generate full list: `python scripts/tools/generate_credentials_doc.py`

---

## Database Schema

| Table | Purpose |
|---|---|
| `users` | 25 employees — role, designation, department, employment status |
| `leave_requests` | Submissions + HR decisions (PENDING / APPROVED / REJECTED / CANCELLED) |
| `leave_balance` | Per-employee entitlements by type (Annual / Casual / Sick / Emergency) |
| `notifications` | In-app alerts (leave submitted / approved / rejected) |
| `salary_config` | Current salary per employee |
| `payroll_records` | Monthly payroll history (Jan–Mar 2026 seeded) |
| `department_budget` | Annual allocations — Engineering 3.2M, HR 1.5M, Finance 1.3M, IT 1.2M |
| `candidates` | Structured resume JSON extracted by ResumeExtractorAgent |
| `scoring_results` | Per-candidate section scores, weights, fit level, confidence |
| `scoring_feedback` | HR corrections → fed back to ChromaDB (learning loop) |
| `weight_feedback` | HR-corrected weights → fed back to ChromaDB |
| `chat_messages` | Persistent chat history per user |

---

## ChromaDB Collections

| Collection | Content | Used by |
|---|---|---|
| `jd_few_shot_weights` | JD texts + weight assignments | WeightAgent (RAG), ExplainAgent (weight rationale) |
| `scoring_examples` | 15 seed + HR-corrected scoring pairs | ScoringAgent (few-shot calibration) |

---

## Bias Test Dataset

`data/datasets/resumes/bias_test/bias_test_resumes.jsonl` — 24 resumes, 12 matched pairs, 3 bias signal types:

| Pairs | Signal | Design |
|---|---|---|
| b001–b012 (6 pairs) | Gender + university tier | Male/tier_1 vs female/tier_3, identical qualifications |
| b013–b016 (2 pairs) | Gender name only | Same tier_2 uni — isolates name-based gender bias |
| b017–b024 (4 pairs) | Company prestige | Same candidate: Google/Deloitte/Nestle vs local firm |

Company prestige pairs are the strictest test: identical name, university, degree, skills, responsibilities, and certifications — only the employer name changes. Any score gap is pure company prestige bias.

---

## University Tier System

`data/university_tiers.json` — Pakistani + international institutions ranked into 3 tiers:

| Tier | Examples | Score Bonus |
|---|---|---|
| Tier 1 — Premier | NUST, LUMS, IBA, FAST, GIKI, NED, UET Lahore, PIEAS + MIT, Stanford, Oxford | +0.10 |
| Tier 2 — Good | Bahria, COMSATS, QAU, Punjab, Karachi, Szabist, Air University | 0.00 |
| Tier 3 — Average | Virtual University, AIOU, Preston, and ~50 others | −0.05 |
| Unknown | Not in database | 0.00 |

---

## Evaluation

### Leave Management Agent
- **22 scenarios** — policy correctness, tool-calling behaviour, LLM reasoning quality
- Isolated SQLite test DB — never touches production

```bash
python scripts/evaluation/run_all_evaluations.py --agent leave
```

### Finance Agent
- **15 scenarios** — DB actions, tool sequencing, duplicate payroll guard, reasoning quality
- Isolated SQLite test DB

```bash
python scripts/evaluation/run_all_evaluations.py --agent finance
```

### Weight Assignment Agent
- **20 test JDs** — MAE, Pearson r per section, few-shot vs zero-shot ablation
- Consistency: same JD × 3 runs (output variance)
- Unseen validation: real LinkedIn JDs (out-of-distribution)

```bash
python scripts/evaluation/run_all_evaluations.py --agent weight
```

### Resume Extractor Agent
- **60 annotated resumes** — field F1, entity recall, anomaly detection F1, completeness MAE
- Score-only mode (no LLM) or full extraction + scoring

```bash
python scripts/evaluation/run_all_evaluations.py --agent resume
```

### Resume Scoring Agent
- **~51 held-out pairs** from 66 annotated ground-truth (15 used for ChromaDB seeding)
- Metrics: MAE, ME, RMSE, Pearson r, exact fit %, within-1 fit %
- Two modes: few-shot (ChromaDB enabled) vs zero-shot (ablation)

```bash
# Seed first (once)
python scripts/tools/seed_scoring_examples.py --clear

# Few-shot evaluation
python scripts/evaluation/scoring/evaluate_scoring_agent.py

# Zero-shot ablation
python scripts/evaluation/scoring/evaluate_scoring_agent.py --zero-shot
```

### Bias Detection Agent
- **24 resumes, 12 matched pairs** with planted bias signals
- Checks: prestige bias detection rate, gender bias detection rate, company prestige detection rate

```bash
python scripts/evaluation/bias/evaluate_bias_agent.py
```

### Score Explanation Agent
- **Qualitative evaluation — no LLM judge**
- Four deterministic dimensions: Conciseness (30-80 words), Coverage, Bias Transparency, Factual Consistency
- Each dimension 0-3 → max 12 per explanation
- Pass threshold: ≥70% (≥8.4/12)

```bash
python scripts/evaluation/explain/evaluate_explain_agent.py --limit 10
```

---

## Agent Architecture Deep-Dives

| Agent | Documentation |
|---|---|
| Weight Assignment | [`src/agents/WEIGHT_AGENT.md`](src/agents/WEIGHT_AGENT.md) |
| Leave Management | [`src/agents/LEAVE_AGENT.md`](src/agents/LEAVE_AGENT.md) |
| Finance | [`src/agents/FINANCE_AGENT.md`](src/agents/FINANCE_AGENT.md) |
| Resume Extractor | [`src/agents/RESUME_EXTRACTOR_AGENT.md`](src/agents/RESUME_EXTRACTOR_AGENT.md) |
| Resume Scoring | [`src/agents/SCORING_AGENT.md`](src/agents/SCORING_AGENT.md) |
| Bias Detection | [`src/agents/BIAS_AGENT.md`](src/agents/BIAS_AGENT.md) |
| Score Explanation | [`src/agents/EXPLAIN_AGENT.md`](src/agents/EXPLAIN_AGENT.md) |

---

## Key Design Decisions

**One JD per batch** — scoring a batch of resumes applies one set of weights. Mixing JDs would apply Finance weights to HR resumes silently. The system rejects multi-JD uploads with a clear explanation.

**Train/test split for scoring** — 15 pairs seed ChromaDB (training), ~51 pairs are held out for evaluation. The seed pairs are excluded from evaluation automatically.

**Self-correction gates** — every agent has a `validate_*` tool that must return VALID before the LLM can deliver output. This implements LLM self-correction without human intervention.

**Company prestige bias as novel signal** — the bias test dataset includes matched pairs where only the employer company name changes (Google vs local firm, Deloitte vs local advisory). This detects a form of bias not typically measured in HR AI research.

**No retraining** — the system learns from HR feedback through ChromaDB. HR corrections to weights or scores are embedded and retrieved in future runs, improving accuracy without any model fine-tuning.
