# Multi-Agent HR System — Architecture (Mermaid)

Hand-crafted from source code in src/graph/main_graph.py.
Paste the block below at https://mermaid.live

```mermaid
---
config:
  flowchart:
    curve: linear
    nodeSpacing: 60
    rankSpacing: 50
---
flowchart TD
    START([START]) --> intent

    intent["<b>intent_node</b><br/>LLM classifies intent<br/>+ extracts parameter slots"]

    intent --> auth

    auth{"<b>auth_node</b><br/>Role permitted<br/>for this intent?"}

    auth -- "NO — access denied" --> BLOCKED(["BLOCKED → END"])
    auth -- "YES" --> slot_check

    slot_check{"<b>slot_check_node</b><br/>All required<br/>params present?"}

    slot_check -- "NO — ask user" --> FOLLOWUP(["Follow-up → next turn"])
    FOLLOWUP -. "user replies next turn" .-> START

    slot_check -- "YES" --> route_intent

    route_intent{"<b>route_intent</b><br/>Select ONE branch<br/>based on intent"}

    %% ── Ops branches ────────────────────────────────────────────────
    route_intent -- "LEAVE_*" --> leave
    route_intent -- "FINANCE_*" --> finance
    route_intent -- "PROJECT_*" --> project
    route_intent -- "GENERAL / UNKNOWN" --> general

    leave["<b>leave_node</b><br/>LeaveManagementAgent<br/>8 tools<br/>apply · cancel · approve<br/>check balance · history"]

    finance["<b>finance_node</b><br/>FinanceAgent<br/>7 tools<br/>budget · expenses · payroll"]

    project["<b>project_node</b><br/>ProjectManagementAgent<br/>7 tools + ChromaDB<br/>status · timeline · Gantt"]

    general["<b>general_node</b><br/>Direct LLM — no tools<br/>conversational fallback"]

    %% ── HR Resume Pipeline branches ─────────────────────────────────
    route_intent -- "HR_EXTRACT_RESUME" --> resume
    route_intent -- "HR_SCORE_WITH_JD<br/>HR_SCORE_WITHOUT_JD" --> scoring_fanout
    route_intent -- "HR_BIAS_CHECK" --> bias
    route_intent -- "HR_EXPLAIN_SCORE" --> explain
    route_intent -- "HR_JD_WEIGHT_ASSIGN" --> hr_pipeline

    resume["<b>resume_node</b><br/>ResumeExtractorAgent<br/>7 tools<br/>parse PDF · DOCX · TXT<br/>save candidate profile"]

    hr_pipeline["<b>hr_pipeline_node</b><br/>WeightAssignAgent<br/>assign section weights<br/>for a given JD"]

    %% ── Parallel scoring fan-out ─────────────────────────────────────
    scoring_fanout["<b>scoring_fanout</b><br/>pass-through<br/>triggers parallel branches"]

    scoring_fanout --> parallel_weight
    scoring_fanout --> parallel_extract

    parallel_weight["<b>parallel_weight_node</b><br/>WeightAssignAgent<br/>LLM assigns JD weights<br/>runs simultaneously"]

    parallel_extract["<b>parallel_extract_node</b><br/>PDF · DOCX text extraction<br/>CPU-bound<br/>runs simultaneously"]

    parallel_weight --> scoring
    parallel_extract --> scoring

    scoring["<b>scoring_node</b><br/>ResumeScoringAgent<br/>13 tools<br/>reads pre-computed weights<br/>+ extracted text from state<br/>scores · ranks · fit level"]

    bias["<b>bias_node</b><br/>BiasAgent<br/>7 tools<br/>fairness audit<br/>name · university · distribution"]

    explain["<b>explain_node</b><br/>ExplainAgent<br/>5 tools<br/>XAI score explanation<br/>strengths · gaps · evidence"]

    scoring -. "auto-chain<br/>batch ≥ 2 candidates" .-> bias

    %% ── All paths end ────────────────────────────────────────────────
    leave --> END_L([END])
    finance --> END_F([END])
    project --> END_P([END])
    general --> END_G([END])
    resume --> END_R([END])
    hr_pipeline --> END_H([END])
    bias --> END_B([END])
    explain --> END_E([END])
    scoring --> END_S([END])

    %% ── Styles ───────────────────────────────────────────────────────
    classDef pipeline fill:#1A237E,color:#fff,stroke:#fff
    classDef decision fill:#4A148C,color:#fff,stroke:#fff
    classDef ops fill:#4E342E,color:#fff,stroke:#fff
    classDef hr fill:#1B5E20,color:#fff,stroke:#fff
    classDef parallel fill:#004D40,color:#fff,stroke:#fff
    classDef terminal fill:#263238,color:#fff,stroke:#fff
    classDef warn fill:#B71C1C,color:#fff,stroke:#fff

    class intent pipeline
    class auth,slot_check,route_intent decision
    class leave,finance,project,general ops
    class resume,hr_pipeline,bias,explain hr
    class scoring_fanout,parallel_weight,parallel_extract,scoring parallel
    class START,END_L,END_F,END_P,END_G,END_R,END_H,END_B,END_E,END_S terminal
    class BLOCKED,FOLLOWUP warn
```
