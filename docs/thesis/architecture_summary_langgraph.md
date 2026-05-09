# Architecture Summary: Multi-Agent HR Intelligence Platform

## 1. System Overview and Research Objective

This thesis system is a multi-agent, multi-domain HR intelligence platform designed to support real organizational workflows such as resume extraction, weighted candidate scoring, explainability, fairness checks, leave management, and cross-domain operational queries. The system is not a single prompt-response chatbot. Instead, it is an orchestrated execution graph where each step has a defined role, input contract, and output contract.

The central research objective is to demonstrate that a graph-orchestrated, role-aware multi-agent architecture can provide:

- Better control over workflow order and branching than monolithic LLM calls.
- Better reliability for enterprise-like operations (authentication, authorization, slot checks, deterministic fallbacks).
- Better auditability and transparency for high-stakes decisions such as hiring.
- Better extensibility for adding domain-specific capabilities without rewriting the whole assistant.

In practical terms, the system must answer both transactional and analytical requests, for example:

- "Extract this attached resume into section-wise structured JSON."
- "Score candidates against this JD with weighted criteria."
- "Explain why candidate X received this score."
- "Run bias checks for this candidate batch."
- "Handle leave requests and general organizational queries."

The architecture explicitly separates control-plane logic (intent routing, auth checks, slot validation, graph transitions) from data-plane logic (extracting documents, scoring sections, retrieving examples, storing records, generating explanations).


## 2. Why LangGraph as the Orchestration Backbone

### 2.1 Problem Framing

The system is not a linear chain. It contains:

- Conditional routing by intent.
- Role-based access constraints.
- Multi-turn slot filling.
- Parallel sub-workflows (JD weight assignment and resume extraction).
- Optional standalone branches (bias-only audit, explain-only mode).
- Deterministic and LLM-assisted steps combined in one flow.

This naturally maps to a stateful directed graph, which is why LangGraph is used.

### 2.2 Why LangGraph Instead of AutoGen, CrewAI, and Similar Frameworks

#### A) LangGraph vs AutoGen

AutoGen is strong for conversational multi-agent collaboration patterns (agents talking to each other), but this thesis requires strict workflow control with predictable transition boundaries. The primary requirement is not open-ended agent-to-agent debate; it is explicit graph governance over production-like steps.

LangGraph was preferred because:

- Node/edge semantics align directly with enterprise workflow modeling.
- Conditional edges are explicit and inspectable.
- Parallel fan-out/fan-in is straightforward for pipeline acceleration.
- State object is shared and typed around operational fields (`intent`, `slots`, `uploaded_files`, `scored_resumes`, etc.).
- It is easier to enforce deterministic guards around LLM calls.

#### B) LangGraph vs CrewAI

CrewAI is effective for role-based "crew" collaboration, but this project prioritizes deterministic routing and strongly structured state transitions over free-form cooperative dialogue between autonomous agents. Crew-style planning can be useful for ideation tasks; however, thesis goals required consistent, repeatable control flow with auditable checkpoints.

LangGraph was selected because:

- It supports clean separation of node responsibilities.
- It minimizes hidden control logic.
- It provides explicit graph visualization and inspectable transitions.
- It is easier to attach progress reporting to known node events.

#### C) LangGraph vs "single agent + tools" baseline

A single-agent ReAct design can work for small demos, but it becomes brittle under:

- Heterogeneous intents (HR, leave, project, finance, general).
- Permission-sensitive actions.
- Multi-step dependent operations with parallel branches.
- Need for explicit error handling per workflow stage.

The graph model gives disciplined orchestration while still allowing each node to use LLM+tools internally where needed.


## 3. Core Architecture Layers

### 3.1 Interface Layer (Streamlit)

The UI layer handles:

- Login/session context.
- File attachment intake (JD/resume uploads).
- Multi-turn chat state.
- Real-time workflow status messages from graph execution.

It is intentionally thin: business orchestration is delegated to the graph.

### 3.2 Orchestration Layer (LangGraph)

The main orchestrator defines global flow:

`START -> intent -> auth -> slot_check -> route_intent -> (domain node) -> END`

For scoring intents, route logic enters a parallel pattern:

`route_intent -> scoring_fanout -> (parallel_weight + parallel_extract) -> scoring -> explain -> END`

This design captures two critical thesis goals:

1. Operational throughput: independent tasks execute concurrently.
2. Explainability by default: scoring is followed by explanation.

### 3.3 Domain Agent Layer

Domain nodes host domain-specific agents and tools. Key capability groups:

- HR extraction/scoring/explainability/bias/correction pipeline.
- Leave workflow operations.
- Project and finance handling (depending on role/intent scope).
- General query fallback with deterministic shortcuts for common admin questions.

### 3.4 Data and Memory Layer

Persistent components include:

- Relational storage (users, chat, results, operational records).
- Chroma/vector stores for example retrieval and calibration context.
- JSON artifacts for structured extracted resumes and evaluation outputs.

State is split between:

- Session-level state for active conversation workflow.
- Persistent records for audit/reproducibility.


## 4. Why Intent Classification Exists (and Why It Is First)

Intent classification is the control gateway for heterogeneous user messages. Without intent, every request would be treated as an unconstrained free-form question, creating ambiguity, increased hallucination risk, and unstable workflow selection.

Intent is needed to decide:

- Which domain node should run.
- Which slots are mandatory.
- Which permission set applies.
- Which progress/status path to show in UI.

In this architecture, intent is not only a label; it is a graph transition key. The intent step therefore converts natural language into an executable workflow decision.


## 5. Why Authentication and Authorization Are Separate Stages

The system explicitly performs:

1. Authentication/session identity validation (who is the user?).
2. Authorization check (is this role allowed to invoke this intent?).

This is essential because HR and non-HR users have materially different capabilities. For example:

- HR/DBA may run candidate scoring and extraction workflows.
- Other roles may be restricted to leave/general paths.

Embedding this check as a dedicated graph node gives:

- Security visibility.
- Early failure for prohibited actions.
- Reusable governance independent of downstream agent implementation.

In high-impact domains (hiring), this separation is mandatory for compliance-style reasoning and thesis defensibility.


## 6. Slot Validation and Controlled Prompting

After auth, the graph runs slot validation. This stage asks: "Do we have all required inputs for this intent?"

Examples:

- Scoring with JD requires JD context and candidate resume(s).
- Scoring without JD requires role information to retrieve weights.
- Explanation requests require a target candidate or prior scored result.

If required slots are missing, the graph exits with a precise follow-up request instead of guessing. This prevents low-quality speculative outputs and supports structured multi-turn completion.


## 7. Parallel Scoring Branch Design

The dedicated scoring branch uses `scoring_fanout` as a control node to launch two independent tasks:

- `parallel_weight`: derive/retrieve JD section weights.
- `parallel_extract`: parse and structure resume content.

Both feed `scoring`, which executes only after both inputs are ready.

### Why this design matters

- Weight assignment and extraction are independent; serial execution wastes latency.
- Parallelization lowers total response time for the highest-value HR workflow.
- Explicit fan-out/fan-in in the graph is easy to communicate in thesis diagrams.

### Why `scoring_fanout` is a separate node

It is a structural orchestrator node, not a business node. It exists so graph-level parallel edges remain explicit and auditable. This improves readability and aligns with formal workflow representation.


## 8. Explainability and Bias as Distinct but Connected Functions

The architecture treats explainability and bias as separate responsibilities:

- Explainability: why this candidate got this score (section logic, weights, gaps).
- Bias detection: whether ranking outcomes show fairness-risk patterns.

This separation is important methodologically. Explainability alone does not guarantee fairness, and fairness checks alone do not explain per-candidate rationale. Keeping both agents explicit avoids conflating interpretability with bias mitigation.

In current flow, explanation is auto-invoked after scoring to ensure score outputs remain interpretable for end users.


## 9. Multi-Domain, Multi-Workflow Conversation Model

A useful thesis term for this architecture is:

**"Role-Aware Multi-Domain Graph-Orchestrated Conversational System."**

Alternative shorter phrasing:

**"Graph-Orchestrated Multi-Agent Enterprise Assistant."**

Key properties:

- One conversational entry point, multiple domain workflows.
- Shared control-plane logic (intent/auth/slot/routing).
- Domain-specialized execution nodes.
- Reusable, auditable transition logic.

This is stronger than "a chatbot with many prompts" because the system manages conversation as workflow state, not only as text context.


## 10. Agent Inventory and Functional Count

From the orchestrator perspective, active operational nodes include:

- Intent node
- Auth node
- Slot-check node
- Route node
- Leave node
- Resume extraction node
- Bias node
- Explain node
- Correction node
- HR pipeline node
- Finance node
- Project node
- General node
- Scoring fanout node
- Parallel weight node
- Parallel extract node
- Scoring node

In addition to these graph nodes, several internal agent/tool components are invoked within nodes (for example scoring internals, extraction internals, retrieval/validation tools, and persistence routines).


## 11. Engineering Trade-offs and Design Decisions

### 11.1 Determinism vs Flexibility

The system deliberately uses deterministic guards around LLM behavior (auth checks, slot checks, fallback paths, structured outputs). This trades some conversational freedom for operational reliability, which is appropriate for HR decision support.

### 11.2 Explicit Graph Complexity vs Monolithic Simplicity

A graph introduces visible complexity (more nodes/edges), but that complexity is real in the business process. Making it explicit improves maintainability and thesis transparency.

### 11.3 Modular Evolution

Because node responsibilities are bounded, each domain can evolve independently:

- Scoring heuristics can be refined without changing leave workflows.
- Bias checks can be upgraded without rewriting extraction logic.
- New domains can be added via routing expansion.


## 12. Limitations and Future Improvements

Current limitations:

- Explanation quality still depends on LLM response consistency.
- Role inference from weak JD text can degrade scoring context.
- Some branches still require stronger post-processing for UX consistency.

Future enhancements:

- Add stricter explanation validation with section-cited evidence.
- Add richer routing analytics (intent confusion matrix in production).
- Introduce standardized observability dashboard for node-level latency and failure modes.
- Extend fairness evaluation to richer protected-attribute simulations and counterfactual testing.


## 13. Conclusion

The architecture demonstrates why graph orchestration is a strong fit for enterprise-style multi-agent systems: it unifies natural-language interfaces with controlled workflow execution, domain isolation, role-aware security, and interpretable outputs. LangGraph was selected not as a convenience library but as an architectural match for conditional branching, parallel execution, and auditable state transitions.

For this thesis context, the resulting system is best characterized as a role-aware, graph-orchestrated multi-domain AI assistant that moves beyond "chatbot behavior" into structured decision-support operations.

## 14. Stateless vs Stateful: What This System Actually Is

This system is **not purely stateless** and **not a long-term autonomous memory agent** either.  
It is best described as:

**Session-stateful orchestration with persistent storage-backed memory.**

### 14.1 Why people call LLM apps "stateless"

A plain LLM API call is stateless: each call has no built-in memory unless previous context is sent again. If you call an LLM endpoint with just one prompt, it cannot remember prior turns by itself.

### 14.2 Why your architecture is not stateless

Your graph run carries an explicit `AgentState` object that is updated node-by-node. The state contains execution-critical fields such as:

- `intent`, `slots`, `missing_slots`
- `allowed`, `response`, `error`
- `uploaded_files`
- `jd_weights`, `extracted_resumes`, `scored_resumes`
- conversation slice in `messages`

That means routing and downstream behavior depend on accumulated state, not only the latest user text.

### 14.3 What kind of statefulness you have

You have state at three levels:

1. **In-graph execution state (short-lived):** `AgentState` for one graph run.
2. **Session state (chat-level):** Streamlit session variables like pending intent/slots and last HR action.
3. **Persistent state (long-lived):** database records and saved artifacts (scoring results, extracted resumes, logs).

So the architecture is not "memoryless"; it has scoped memory with explicit control.

### 14.4 Why this is preferable for thesis and production

- Clear boundaries: what is ephemeral vs persistent is explicit.
- Better debugging: every node reads/writes known fields.
- Better safety: no hidden agent memory mutating behavior across users.
- Better reproducibility: persisted outputs can be audited later.

## 15. Failure Behavior Matrix (Node and Agent Level)

Failure handling follows a layered strategy:

- **Guard/validation failures** (auth, missing slots) terminate early with controlled responses.
- **Node-local failures** are caught where possible and degraded gracefully.
- **Top-level uncaught exceptions** are trapped by `run_graph()` and returned as a safe user-facing message.

### 15.1 Typical failure outcomes

- `intent` failure -> top-level fallback response ("Something went wrong...").
- `auth` denied -> controlled early exit; no downstream agent execution.
- `slot_check` missing inputs -> controlled early exit with follow-up query.
- `parallel_weight` issues -> fallback/default behavior where available.
- `parallel_extract` issues -> resume parsing failure is localized; other paths remain intact.
- `scoring` partial tool-loop failure -> deterministic Python fallback scoring path.
- `bias` auto-check failure in batch mode -> non-fatal note; scoring still returned.
- `explain` failure -> explicit explanation error block instead of app crash.

### 15.2 Failure model figure references

- State lifecycle diagram: `docs/thesis/figures/architecture/fig_state_lifecycle.png`
- Failure-handling flow: `docs/thesis/figures/architecture/fig_failure_handling_flow.png`

These figures are provided to make the control-path behavior and fail-safe routing explicit in the thesis chapter.

