# Modular Multi-Agent System for End-to-End Automated Recruitment and Resume Scoring

**MS Data Science Thesis — Bahria University Islamabad**
**Author:** Hassam Kafeel

---

## Overview

This project implements a modular, LangGraph-based multi-agent system for the Bahria University AI Center HR Management System. The system handles automated resume scoring, HR recruitment pipeline management, leave management, and finance department operations — all through a conversational chat interface.

## Architecture

```
User (Streamlit UI)
        |
        v
   Intent Node  <-- LLM classifies message + extracts slots
        |
   Auth Node    <-- checks role permissions
        |
   Slot Check   <-- ensures required data is present
        |
   Router
   /    |    \     \
Leave  HR   Finance  General
Node  Node   Node    Node
```

All agents share a single `AgentState` object flowing through the LangGraph `StateGraph`.

## Agents

| Agent | Status | Description |
|---|---|---|
| **Intent Agent** | Done | Classifies user messages into structured intents using LLM |
| **Auth Node** | Done | Role-based access control for all intents |
| **Slot Check Node** | Done | Multi-turn slot filling for incomplete requests |
| **Leave Node** | Done | Submit, view, approve/reject leave requests |
| **HR Pipeline Node** | In Progress | Resume scoring, JD weight assignment, ranking |
| **Weight Assign Agent** | Done | Assigns importance weights to JD sections via few-shot LLM |
| **Finance Node** | Done | Payroll, salary overview, increments, budget tracking |
| **General Node** | Done | Freeform Q&A, greetings, help |

## Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit 1.55 |
| Orchestration | LangGraph |
| LLM | Ollama (llama3:8b) via LangChain |
| Database | SQLite (WAL mode) |
| Vector Store | ChromaDB |
| Embeddings | sentence-transformers |
| Auth | bcrypt |

## Project Structure

```
app/                    Streamlit UI
  pages/                Login, Chat, HR Dashboard, Leave, DBA, Change Password
  sidebar.py            Navigation + user info
  style.py              Global CSS + branding

src/
  agents/               Intent agent, Weight assignment agent
  db/                   SQLite models + DatabaseManager
  graph/                LangGraph orchestrator
    nodes/              auth, intent, slot_check, leave, hr_pipeline, finance, general
    permissions.py      Intent enum + role permissions + slot schemas
    state.py            Shared AgentState TypedDict
  llm/                  Ollama client wrapper
  prompts/              YAML prompt specifications
  schemas/              Pydantic schemas (resume, weights)
  utils/                Config, logger, prompt loader
  vector_store/         ChromaDB manager

scripts/
  seed_finance_data.py  Seed employees, salaries, budgets, sample payroll
  create_embeddings.py  Build ChromaDB vector store for few-shot examples
  evaluate_weight_agent.py  Evaluate weight assignment agent performance
  run_weight_agent.py   Run weight agent on a single JD

data/
  hr_system.db          SQLite database
  vector_db/            ChromaDB persistent store
  datasets/             JD datasets (few-shot + test sets)
  ground_truth/         Manually scored evaluation data

evaluations/            Agent evaluation results and reports
```

## Setup

```bash
# 1. Clone and create virtual environment
python -m venv .venv
source .venv/Scripts/activate   # Windows
pip install -r requirements.txt

# 2. Start Ollama (required for LLM)
ollama pull llama3:8b
ollama serve

# 3. Seed database
python scripts/seed_finance_data.py
python scripts/create_embeddings.py

# 4. Run the app
streamlit run app/main.py
```

## Default Login

| Role | Name | PIN | Password |
|---|---|---|---|
| DBA | Hassam Kafeel | 01-249232-009 | Hassam@1 |
| Finance Manager | Zara Khan | 01-100-004 | Zara@123 |
| HR Manager | Nadia Hussain | 01-100-002 | Nadia@123 |

Full credentials visible to DBA in the Manage Employees page.

## Database Schema

- `users` — employees with role, designation, department
- `user_credentials` — plain-text passwords (DBA view only)
- `leave_requests` — employee leave submissions + HR decisions
- `notifications` — in-app alerts
- `salary_config` — current salary configuration per employee
- `payroll_records` — processed monthly payroll history
- `department_budget` — annual budget allocations
- `chat_messages` — persistent chat history per user

## What Remains

- [ ] Resume extraction agent (PDF/DOCX parsing → structured schema)
- [ ] Resume scoring against JD (cosine similarity + LLM scoring)
- [ ] Bias detection agent
- [ ] Explainability agent (why did candidate score X)
- [ ] HR pipeline full integration in `hr_pipeline_node.py`
- [ ] Expense claims module (Finance extension)
