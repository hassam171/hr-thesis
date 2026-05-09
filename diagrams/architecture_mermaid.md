# Multi-Agent HR System - Thesis Diagrams (Mermaid)

Derived from `src/graph/main_graph.py`.
Paste either block in https://mermaid.live for export to SVG/PNG/PDF.

## Figure A - Full LangGraph Orchestrator

```mermaid
flowchart TD
    S([START]) --> I[intent]
    I --> A[auth]
    A -->|blocked| E([END])
    A -->|allowed| SC[slot_check]
    SC -->|missing slots| E
    SC -->|ok| R[route_intent]

    R -->|LEAVE_*| L[leave]
    R -->|FINANCE_*| F[finance]
    R -->|PROJECT_*| P[project]
    R -->|GENERAL / UNKNOWN / ADMIN_*| G[general]
    R -->|HR_EXTRACT_RESUME| RE[resume]
    R -->|HR_JD_WEIGHT_ASSIGN / HR_RANK_*| HP[hr_pipeline]
    R -->|HR_CORRECT_WEIGHTS / HR_CORRECT_SCORES| C[correction]
    R -->|HR_BIAS_CHECK| B[bias]
    R -->|HR_EXPLAIN_SCORE| X[explain]
    R -->|HR_SCORE_WITH_JD / HR_SCORE_WITHOUT_JD| SF[scoring_fanout]

    SF --> PW[parallel_weight]
    SF --> PE[parallel_extract]
    PW --> SCO[scoring]
    PE --> SCO

    L --> E
    F --> E
    P --> E
    G --> E
    RE --> E
    HP --> E
    C --> E
    B --> E
    X --> E
    SCO --> E
```

## Figure B - Scoring Branch (Zoomed)

```mermaid
flowchart LR
    IN([Scoring intent]) --> FAN[scoring_fanout]
    FAN --> W[parallel_weight<br/>WeightAssignAgent]
    FAN --> EX[parallel_extract<br/>Resume text extraction]
    W --> SC[scoring_node<br/>ResumeScoringAgent]
    EX --> SC
    SC -. auto bias check<br/>batch >= 2 .-> BIAS[bias_node]
    SC --> OUT([END])
    BIAS --> OUT
```
