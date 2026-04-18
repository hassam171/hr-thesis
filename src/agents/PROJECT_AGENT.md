# Project Management Agent — Architecture & Design

**File:** `src/agents/project_agent.py`  
**Node:** `src/graph/nodes/project_node.py`  
**Thesis:** Multi-Agent HR Recruitment System — Bahria University  
**Author:** Hassam Kafeel

---

## What It Does

The Project Management Agent answers natural language management questions about a portfolio
of 30 pressure vessel fabrication projects at XYZ Engineering (Pvt) Ltd. It reads project
status reports embedded in ChromaDB and returns factual, structured answers.

Questions it handles:

| Question Type | Example |
|---|---|
| Portfolio overview | "How many projects are delayed?" |
| Specific project status | "What is the current status of PV-2024-005?" |
| Timeline / Gantt | "Show me the phase timeline for PV-2024-008" |
| Material shortages | "Which projects have PPC material shortages?" |
| Team assignment | "Who is the project manager for PV-2025-001?" |
| Financial health | "What is the on-time delivery rate?" |

---

## Manufacturing Pipeline

Every project at XYZ Engineering follows a 12-phase fabrication lifecycle:

```
Order Received
     │
     ▼
1. Design & Engineering      ← GA drawings, calculations, ASME code compliance
     │
     ▼
2. BOQ Preparation           ← Bill of Quantities (costings)
     │
     ▼
3. Client Approval           ← GA drawing sign-off by client / TPI
     │
     ▼
4. BOM Release by PPC        ← Bill of Materials released to Production Planning & Control
     │
     ▼
5. Material Procurement      ← PPC orders plates, flanges, electrodes, pipes
     │
     ▼
6. Shop Floor — Cutting      ← Plates cut to profile
     │
     ▼
7. Shop Floor — Welding      ← Shell courses, nozzles, internals welded
     │
     ▼
8. Shop Floor — Assembly     ← Internals fitted, nozzles aligned
     │
     ▼
9. NDT & Testing             ← RT / UT / MT + Hydrotest (1.5× design pressure)
     │
     ▼
10. Surface Treatment        ← Blasting, primer, painting
     │
     ▼
11. Final Inspection         ← Client + Third-Party Inspector witness
     │
     ▼
12. Dispatch & Delivery      ← Transport to client site
```

**PPC (Production Planning & Control)** is a critical department that:
- Maintains warehouse stock of common materials (SA-516 plates, flanges, electrodes)
- Issues materials against each project's BOM
- Material shortages at PPC cascade into shop-floor delays

---

## Architecture — ReAct Tool-Calling Agent

The agent uses LangChain's `bind_tools()` so the **LLM decides** which tools to call and
in what order, based on the question. Python does not hard-code the tool sequence.

### Tools (7)

| # | Tool | Purpose | Returns |
|---|---|---|---|
| 1 | `search_projects(query)` | Semantic vector search across all 30 project documents | Top matching projects with ID, status, client |
| 2 | `get_project_detail(project_id)` | Full status report for one project | Complete report text (all 10 sections) |
| 3 | `get_timeline(project_id)` | Phase timeline, Gantt chart, milestone status | Sections 3, 4, 6 (timeline + Gantt + milestones) |
| 4 | `get_material_status(project_id)` | PPC material issues and shortages | Section 5 for one project or shortage list for all |
| 5 | `get_team_info(project_id)` | Project manager, team leads, client name | Section 1 |
| 6 | `summarize_portfolio(filter_status)` | Portfolio-wide counts, on-time rate | Aggregated stats + all-project summary table |
| 7 | `validate_report(report_json)` | Self-correction gate before final response | "VALID: ready to deliver" or "INVALID: \<reason\>" |

### Tool-Calling Loop (max 10 iterations)

```
User question
     │
     ▼
SystemMessage: role definition + tool protocol
HumanMessage:  user's question
     │
     ▼  Iteration 1
LLM → picks most relevant tool
     │
     ▼
Tool executes → returns data
     │
     ▼  Iteration 2
LLM → refines or calls more tools if needed
     │
     ▼  ...
     │
     ▼  Iteration N-1 (MANDATORY)
LLM → validate_report(json.dumps({"response": "planned answer"}))
     │
     ├── "VALID"   → LLM delivers final response
     │
     └── "INVALID" → LLM corrects and re-validates (counts as another iteration)
```

### What `validate_report` Checks

1. Response is not empty (minimum 20 characters)
2. Response is not too brief (minimum 15 words)
3. No hallucinated project IDs — any `PV-YYYY-NNN` mentioned must be in the valid range
   PV-2024-001 to PV-2025-015
4. If all checks pass → sets `_ctx["validated"] = True`

---

## Data: 30 Project Documents

Projects cover the 2024 and 2025 portfolio:

| Range | Count | Status Distribution |
|---|---|---|
| PV-2024-001 to PV-2024-015 | 15 | Mix of delivered, in-progress, delayed |
| PV-2025-001 to PV-2025-015 | 15 | Mix of early phases, some delivered |

**Common delay causes captured in the data:**
- Client-initiated design revision (scope creep)
- PPC material shortage (SA-516 plates, SA-105 flanges)
- Weld rejection requiring repair + re-RT
- Third-party inspector scheduling conflicts
- Transport restrictions for remote site delivery

---

## ChromaDB Integration

Project documents are embedded into ChromaDB collection `project_documents`:

```python
COLLECTION   = "project_documents"
PROJECTS_DIR = data/datasets/projects/raw/  # 30 × .txt files

# Indexing (one-time, on first run)
agent.index_projects()
# → reads all .txt files
# → embeds first 3000 chars per document
# → stores metadata: project_id, status, client, on_time, contract_value
```

**Fallback:** If ChromaDB is unavailable, tools fall back to direct text-file scanning
with keyword matching. The agent degrades gracefully without crashing.

---

## Permissions

| Role | Can Query Project Agent? |
|---|---|
| DBA | Yes |
| HR  | Yes |

Intents handled:

| Intent | Triggered by |
|---|---|
| `PROJECT_OVERVIEW` | "summary", "overview", "portfolio", "all projects" |
| `PROJECT_STATUS` | "status of PV-YYYY-NNN", "current phase" |
| `PROJECT_TIMELINE` | "timeline", "gantt", "phases", "schedule" |
| `PROJECT_MATERIAL` | "material", "shortage", "PPC", "issued" |
| `PROJECT_TEAM` | "who is", "team", "project manager", "assigned" |
| `PROJECT_QUERY` | Any other project-related question |

---

## Result Object

```python
@dataclass
class ProjectAgentResult:
    response:     str        # Final answer to the user's question
    intent:       str        # Detected intent label
    project_ids:  list[str]  # PV-YYYY-NNN IDs mentioned in response
    tools_called: list[str]  # Which tools were called (for audit)
    confidence:   float      # min(1.0, unique_tools_called / 7)
    latency_ms:   float      # End-to-end response time
    validated:    bool       # Whether validate_report() passed
```

**Confidence formula:** `min(1.0, unique_tools_used / 7)` — rewards using multiple
verification tools before responding.

---

## LLM Configuration

| Setting | Value |
|---|---|
| Temperature | 0.1 (near-deterministic — management reports must be consistent) |
| Model | llama3.3:70b-instruct-q4_K_M (via Ollama local inference) |
| Max iterations | 10 |
| validate_report | Mandatory last tool call before every response |

---

## Example Queries

```
Q: "Which projects are currently delayed?"
→ search_projects("delayed projects") or summarize_portfolio("DELAYED")
→ validate_report(...)
→ "Projects currently delayed: PV-2024-005 (28 days — PPC shortage),
   PV-2024-014 (45 days — weld rejection), PV-2024-009 (18 days — client revision)"

Q: "What is the material shortage in PV-2024-013?"
→ get_material_status("PV-2024-013")
→ validate_report(...)
→ "SA-105 6" flanges: 6 of 12 required. Ordered from Quality Steel, ETA 20-Apr-2025.
   Shop floor on hold until flanges received. Estimated 20-day overall delay."

Q: "Show me the portfolio on-time delivery rate"
→ summarize_portfolio("")
→ validate_report(...)
→ "On-Time Delivery Rate: X%. Delivered on time: N, Delivered delayed: M..."
```

---

## Files

| File | Purpose |
|---|---|
| `src/agents/project_agent.py` | Agent class, 7 tools, ReAct loop |
| `src/graph/nodes/project_node.py` | Thin wrapper — calls agent, formats AgentState |
| `src/graph/permissions.py` | MODULE_PROJECT intents, DBA+HR permissions |
| `src/graph/main_graph.py` | Routes "project" intents → project_node |
| `data/datasets/projects/raw/*.txt` | 30 project status reports |
| `scripts/tools/index_projects.py` | One-time ChromaDB indexing script |
| `scripts/tools/convert_projects_to_pdf.py` | Convert .txt → .pdf (reportlab) |
| `scripts/evaluation/project/evaluate_project_agent.py` | 20-question evaluation suite |
