# Modular Multi-Agent System for Automated Recruitment and HR Operations

**MS Data Science Thesis — Bahria University Islamabad**  
**Author:** Hassam Kafeel &nbsp;|&nbsp; **Supervisor:** Dr. Sumaira Kausar

---

## Overview

A LangGraph-orchestrated multi-agent system that automates end-to-end HR recruitment and operations through a single conversational interface. Nine specialised agents handle everything from resume extraction and scoring to bias detection, leave management, and payroll — all coordinated through a deterministic state graph with role-based access control.

Every agent follows the **ReAct pattern**: the LLM reasons, calls tools, observes results, and self-corrects through mandatory validation gates before delivering output.

---

## Agents

| Agent | Role | Key Feature |
|---|---|---|
| **Intent** | Classifies every message, extracts slots | Fast-path heuristic + Pydantic validation |
| **Resume Extractor** | PDF/DOCX → structured 5-section JSON | Completeness score + anomaly detection |
| **Weight Assignment** | JD → per-section weights summing to 10 | RAG (ChromaDB few-shot retrieval) |
| **Resume Scoring** | Candidate × JD → 0–10 score | RAG + few-shot vs zero-shot ablation |
| **Bias Detection** | Audits scored candidate pools | Gender + university prestige signals |
| **Explainability** | 1–2 sentence XAI per candidate | 4-dimension deterministic rubric |
| **Leave Management** | Full leave lifecycle | 11 tools, 7 intents, policy enforcement |
| **Finance** | Payroll, budgets, expense queries | Isolated test DB, duplicate guard |
| **General Query** | Fallback conversational HR assistant | — |

---

## Key Results

| Agent | Metric | Score |
|---|---|---|
| Weight Assignment | Pearson r (few-shot, 50 JDs) | 0.923 |
| Resume Extractor | Composite score (50 resumes) | 89.6% |
| Resume Scoring | Pearson r (few-shot, 107 pairs) | 0.946 |
| Leave Management | Pass rate (22 scenarios) | 100% |
| Explainability | Rubric score (54 candidates) | 95.7% |
| Bias Detection | Recall (gender + prestige) | 1.000 |
| End-to-End Pipeline | Pearson r (67 PDF pairs) | 0.910 |

---

## Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| Orchestration | LangGraph (StateGraph) |
| LLM | Ollama (local inference server) |
| Vector Store | ChromaDB + `all-MiniLM-L6-v2` embeddings |
| Database | SQLite (WAL mode) |
| Validation | Pydantic v2 |
| Document parsing | pdfplumber, python-docx, PyMuPDF |

---

## Setup

```bash
git clone https://github.com/hassam171/hr-thesis.git
cd hr-thesis
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# Configure environment
cp .env.example .env            # set OLLAMA_BASE_URL and model name

# Seed database and vector store
python scripts/setup/seed_finance_data.py
python scripts/setup/create_embeddings.py
python scripts/tools/seed_scoring_examples.py --clear

# Run
streamlit run app/main.py
```

Default credentials: PIN `01-249232-NNN` (001–025), password `FirstName@123`  
Full list: `python scripts/tools/generate_credentials_doc.py`

---

## Evaluation

```bash
# Run all agents
python scripts/evaluation/run_all_evaluations.py

# Individual agents
python scripts/evaluation/run_all_evaluations.py --agent leave
python scripts/evaluation/run_all_evaluations.py --agent weight
python scripts/evaluation/scoring/evaluate_scoring_agent.py          # few-shot
python scripts/evaluation/scoring/evaluate_scoring_agent.py --zero-shot
python scripts/evaluation/bias/evaluate_bias_agent.py
python scripts/evaluation/explain/evaluate_explain_agent.py
```

---

## Project Structure

```
src/agents/          Nine specialised agents
src/graph/           LangGraph state graph, nodes, permissions, RBAC
src/llm/             Ollama LLM client
data/                SQLite DB, ChromaDB vector store, ground-truth datasets
scripts/             Setup, evaluation, and tooling scripts
app/                 Streamlit UI (chat, login, dashboards)
evaluations/         Per-agent results and thesis figures
```
