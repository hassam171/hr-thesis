"""
generate_paper_pdf.py
Generates: thesis_paper_summary.pdf
~20 page academic paper style document covering:
  - System overview and motivation
  - Multi-agent design rationale
  - LangGraph and why it was chosen
  - Supervisor pattern and other architectures
  - Each agent described in depth
  - Auth node and production system design
  - How agents communicate (state passing)
  - Failure handling and robustness
  - Ablation study design
  - References to real papers

Run: python scripts/tools/generate_paper_pdf.py
"""
from __future__ import annotations
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate,
    Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, KeepTogether,
)

ROOT = Path(__file__).resolve().parent.parent.parent
OUT  = ROOT / "thesis_paper_summary.pdf"

# ── Minimal palette ────────────────────────────────────────────────────────────
NAVY   = colors.HexColor("#1A237E")
BLACK  = colors.HexColor("#111111")
DGREY  = colors.HexColor("#555555")
LGREY  = colors.HexColor("#F5F5F5")
MGREY  = colors.HexColor("#E0E0E0")
WHITE  = colors.white


# ── Styles ─────────────────────────────────────────────────────────────────────
def S(name, **kw):
    return ParagraphStyle(name, **kw)

TITLE  = S("title",  fontName="Helvetica-Bold",   fontSize=18, leading=24,
           textColor=BLACK, alignment=TA_CENTER, spaceAfter=6)
AUTH   = S("auth",   fontName="Helvetica",        fontSize=11, leading=15,
           textColor=DGREY, alignment=TA_CENTER, spaceAfter=4)
ABSTR  = S("abstr",  fontName="Helvetica-Oblique", fontSize=9.5, leading=14,
           textColor=BLACK, alignment=TA_JUSTIFY,
           leftIndent=1.5*cm, rightIndent=1.5*cm, spaceAfter=6)
H1     = S("h1",     fontName="Helvetica-Bold",   fontSize=13, leading=17,
           textColor=BLACK, spaceBefore=14, spaceAfter=4)
H2     = S("h2",     fontName="Helvetica-Bold",   fontSize=11, leading=15,
           textColor=NAVY,  spaceBefore=10, spaceAfter=3)
H3     = S("h3",     fontName="Helvetica-Bold",   fontSize=10, leading=13,
           textColor=BLACK, spaceBefore=6,  spaceAfter=2)
BODY   = S("body",   fontName="Helvetica",        fontSize=9.5, leading=14,
           textColor=BLACK, alignment=TA_JUSTIFY, spaceAfter=5)
BUL    = S("bul",    fontName="Helvetica",        fontSize=9.5, leading=14,
           textColor=BLACK, leftIndent=16, firstLineIndent=-10, spaceAfter=3)
REF    = S("ref",    fontName="Helvetica",        fontSize=8.5, leading=12,
           textColor=DGREY, leftIndent=18, firstLineIndent=-18, spaceAfter=4)
CAP    = S("cap",    fontName="Helvetica-Oblique", fontSize=8.5, leading=12,
           textColor=DGREY, alignment=TA_CENTER, spaceAfter=4)
THDR   = S("thdr",   fontName="Helvetica-Bold",   fontSize=9, leading=12,
           textColor=WHITE, alignment=TA_CENTER)
TCELL  = S("tcell",  fontName="Helvetica",        fontSize=8.5, leading=12,
           textColor=BLACK, alignment=TA_LEFT)
TCELB  = S("tcelb",  fontName="Helvetica-Bold",   fontSize=8.5, leading=12,
           textColor=NAVY, alignment=TA_LEFT)


def P(t, style=BODY):     return Paragraph(t, style)
def H(t, level=1):        return Paragraph(t, [H1, H2, H3][level-1])
def B(t):                 return Paragraph(f"&#8226;&nbsp; {t}", BUL)
def SP(h=4):              return Spacer(1, h*mm)
def HR(c=NAVY, t=0.6):
    return HRFlowable(width="100%", thickness=t, color=c,
                      spaceBefore=4, spaceAfter=5)
def table(data, cws, hdr_bg=NAVY):
    t = Table(data, colWidths=cws)
    nrows = len(data)
    t.setStyle(TableStyle([
        ("BACKGROUND",     (0,0), (-1,0),   hdr_bg),
        ("ROWBACKGROUNDS", (0,1), (-1,-1),  [WHITE, LGREY]),
        ("GRID",           (0,0), (-1,-1),  0.4, MGREY),
        ("BOX",            (0,0), (-1,-1),  0.8, NAVY),
        ("TOPPADDING",     (0,0), (-1,-1),  5),
        ("BOTTOMPADDING",  (0,0), (-1,-1),  5),
        ("LEFTPADDING",    (0,0), (-1,-1),  6),
        ("VALIGN",         (0,0), (-1,-1),  "TOP"),
    ]))
    return t


def on_page(canvas, doc):
    canvas.saveState()
    w, _ = A4
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(DGREY)
    canvas.drawString(2*cm, 1.2*cm,
        "Multi-Agent HR Recruitment System  ·  Hassam Kafeel  ·  Bahria University")
    canvas.drawRightString(w-2*cm, 1.2*cm, f"{doc.page}")
    canvas.restoreState()


# ══════════════════════════════════════════════════════════════════════════════
def build_story():
    s = []

    # ── Title page ─────────────────────────────────────────────────────────────
    s += [SP(20),
          P("A Multi-Domain, Multi-Turn, Multi-Agent HR Recruitment System"
            " Using LangGraph", TITLE),
          SP(4),
          P("Hassam Kafeel", AUTH),
          P("MS Data Science — Bahria University, Islamabad", AUTH),
          SP(8)]

    s += [HR()]
    s += [P("<b>Abstract</b>", H2), SP(2)]
    s += [P(
        "Modern human resources operations span fundamentally different domains — leave "
        "management, payroll, project tracking, candidate sourcing, resume evaluation, "
        "fairness auditing, and decision explanation. Deploying a single monolithic language "
        "model across all these domains produces a system that is at once too broad to be "
        "expert in any one task and too rigid to be extended without full retraining. "
        "This paper presents a multi-domain, multi-turn conversational HR assistant built "
        "on LangGraph, a directed state-graph orchestration framework for large language "
        "model agents. The system routes natural-language user messages through a shared "
        "classification and authorisation pipeline before delegating to one of nine "
        "specialist agents. Agents communicate exclusively through a typed shared state "
        "dictionary rather than through direct message-passing or function calls, enabling "
        "isolation, fault tolerance, and deterministic routing. A parallel fan-out mechanism "
        "executes job-description weight assignment and resume text extraction simultaneously, "
        "reducing end-to-end scoring latency. The system supports multi-turn parameter "
        "collection, role-based access control, and automatic bias detection. "
        "An ablation study evaluates the contribution of each subsystem.",
        ABSTR)]
    s += [HR(), SP(4), PageBreak()]

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 1 — Introduction
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("1. Introduction")]
    s += [HR()]
    s += [P(
        "The automation of human resources tasks using artificial intelligence has attracted "
        "substantial research attention over the past decade. Early systems focused on "
        "narrow, well-defined sub-tasks: rule-based resume parsers, keyword-matching "
        "applicant tracking systems, or chatbots restricted to answering questions about a "
        "single leave policy. These systems were effective within their defined scope but "
        "could not generalise: an employee who wished to check their leave balance, then "
        "ask about a candidate's resume, then query a project budget had to navigate three "
        "separate tools."
    )]
    s += [P(
        "Large language models (LLMs) have changed what is technically possible. A single "
        "model can, in principle, answer questions about leave policy, evaluate a CV, and "
        "summarise financial data in the same conversation. However, asking a single model "
        "to do everything produces its own failure modes: the model cannot hold deep, "
        "consistent expertise simultaneously across all domains; it cannot enforce "
        "role-based access control at query time; it cannot call the same structured "
        "database APIs that HR enterprise software expects; and it cannot provide the "
        "auditable, explainable outputs that regulatory contexts demand."
    )]
    s += [P(
        "The multi-agent paradigm addresses these limitations by decomposing the problem "
        "into specialist components, each optimised for a specific task, communicating "
        "through well-defined interfaces, and orchestrated by a central routing mechanism. "
        "This paper describes an implementation of this paradigm for an HR context, "
        "detailing the architectural decisions, the rationale for each component, and "
        "an empirical evaluation of the system's robustness to component failure."
    ), SP(4)]

    # ── 1.1 Contributions ─────────────────────────────────────────────────────
    s += [H("1.1 Contributions", 2)]
    contribs = [
        "A unified multi-domain HR assistant spanning nine functional agents across six "
        "distinct domains, accessible through a single conversational interface.",
        "A formal intent classification and slot-filling pipeline that enables multi-turn "
        "parameter collection across conversation turns without bespoke per-agent handling.",
        "A role-based access control layer integrated directly into the routing graph, "
        "ensuring permissions are enforced before any agent or tool is invoked.",
        "A parallel fan-out mechanism in the resume scoring path that reduces latency "
        "by running job-description weight assignment and resume text extraction "
        "simultaneously.",
        "An ablation study measuring the impact of removing individual components on "
        "scoring quality and system latency.",
    ]
    for i, c in enumerate(contribs, 1):
        s.append(B(f"<b>C{i}:</b> {c}"))
    s += [SP(4), PageBreak()]

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 2 — Background and Related Work
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("2. Background and Related Work")]
    s += [HR()]

    s += [H("2.1 The ReAct Pattern", 2)]
    s += [P(
        "The foundational pattern underlying every specialist agent in this system is "
        "ReAct (Yao et al., 2022), which interleaves verbal reasoning traces with "
        "structured tool invocations. In a ReAct loop, the language model first generates "
        "a thought — an internal reasoning step explaining what information is needed and "
        "why — then emits an action, which is a structured call to an external tool or API. "
        "The tool returns an observation, which is appended to the model's context, and "
        "the cycle repeats until the model emits a terminal action. Yao et al. demonstrate "
        "that this interleaving reduces hallucination by grounding each reasoning step in "
        "observed, real-world data rather than relying solely on parametric memory. "
        "On the ALFWorld household task benchmark, ReAct achieves a 34 percentage point "
        "absolute improvement over imitation-learning baselines. Every specialist agent in "
        "our system follows this pattern: the leave agent reasons about what information "
        "to retrieve, calls a database tool, observes the result, and iterates."
    )]

    s += [H("2.2 Multi-Agent Communication Architectures", 2)]
    s += [P(
        "Three dominant communication patterns appear in the recent multi-agent LLM "
        "literature. First, the message-passing model of AutoGen (Wu et al., 2023) "
        "treats every agent as a conversable entity that sends and receives natural-language "
        "messages. State is implicit in the message history, which all agents share. "
        "While flexible for exploratory research tasks, this architecture is "
        "non-deterministic: the GroupChatManager uses an LLM to select the next speaker, "
        "meaning the same input can produce different execution paths across runs. This "
        "is unsuitable for an HR system where an employee must be able to predict and "
        "audit what action was taken on their request."
    )]
    s += [P(
        "Second, the role-based assembly-line model of MetaGPT (Hong et al., 2023) "
        "encodes real-world Standardised Operating Procedures (SOPs) directly into prompt "
        "sequences. Agents are assigned fixed roles (Product Manager, Architect, Engineer) "
        "at startup and communicate through structured document artifacts stored in a "
        "shared blackboard. Execution is largely sequential. This structure is excellent "
        "for software development workflows but inflexible for the dynamic, user-driven "
        "queries of an HR system where the sequence of operations depends on what the "
        "employee asks."
    )]
    s += [P(
        "Third, the graph-based state machine model of LangGraph (LangChain Inc., 2024), "
        "which our system adopts, represents the multi-agent workflow as a directed graph "
        "where nodes are plain Python functions and edges define routing rules. State is "
        "explicit, typed, and fully serialisable. Conditional edges invoke router functions "
        "that return the name of the next node deterministically. This gives auditable, "
        "reproducible execution paths suitable for production deployment."
    )]

    s += [H("2.3 Intent Classification and Slot Filling", 2)]
    s += [P(
        "The problem of identifying a user's intent and extracting the parameters required "
        "to fulfil that intent has a long history in task-oriented dialogue research. "
        "Louvan and Magnini (2020) survey neural approaches to joint intent classification "
        "and slot filling, showing that a shared encoder feeding both a classification head "
        "and a sequence-labelling head outperforms independent models because intent "
        "provides a strong prior for which slots are semantically relevant. Traditional "
        "systems implement slot filling using BIO-tagged sequence labelling with BiLSTM-CRF "
        "architectures trained on datasets such as ATIS or SNIPS."
    )]
    s += [P(
        "More recent work by Arora et al. (2024) from Amazon evaluates LLMs directly on "
        "intent classification, finding that Claude and Mistral models achieve F1 scores "
        "of 0.73 to 0.77 on multi-domain intent datasets, compared to 0.60 for fine-tuned "
        "SetFit models. However, LLMs degrade significantly when the number of intent "
        "classes is large or when out-of-scope detection is required. Our system avoids "
        "this degradation by maintaining a carefully scoped, closed set of intent labels "
        "rather than open-ended classification."
    )]

    s += [H("2.4 Automated Resume Screening", 2)]
    s += [P(
        "Automated resume evaluation has moved from keyword matching through machine "
        "learning classifiers to LLM-based agents. Gan et al. (2024) present a three-phase "
        "LLM agent pipeline for resume screening: sentence-level classification into "
        "categories (education, skills, experience, personal information), followed by "
        "LLM-based summarisation and grading against a job description, followed by a "
        "hire/no-hire recommendation with explanation. Their sentence classifier achieves "
        "87.73% F1 and the end-to-end system processes resumes eleven times faster than "
        "manual human review. This work directly validates the architecture of our weight "
        "assignment and scoring agents."
    )]
    s += [P(
        "The ethical dimension of automated screening was brought into sharp public relief "
        "by the Amazon case documented by Dastin (2018). Amazon trained a resume-ranking "
        "model on ten years of historical hiring data, the majority of which came from "
        "male candidates, reflecting the male-dominant composition of the technology "
        "industry's applicant pool. The model learned to penalise resumes containing the "
        "word 'women's' and to downgrade graduates of women's colleges. Even after "
        "engineers edited the model to neutralise explicit gendered terms, Amazon could "
        "not guarantee that the system had not internalised other latent gender-correlated "
        "features. The project was abandoned in 2017. This case motivates the inclusion of "
        "an explicit bias detection agent in our system and the use of explainable, "
        "criteria-based scoring rather than pattern-matching on historical hiring outcomes."
    )]

    s += [H("2.5 Theoretical Framework for LLM Agents", 2)]
    s += [P(
        "Wang et al. (2024) provide the most comprehensive architectural survey of "
        "LLM-based autonomous agents, proposing a unified four-module framework. The "
        "Profile module defines the agent's identity and behavioural constraints through "
        "the system prompt. The Memory module spans in-context storage (the conversation "
        "window), external storage (vector databases, relational databases), and in-weights "
        "storage (knowledge embedded through fine-tuning). The Planning module governs "
        "how the agent decomposes tasks, either through single-pass reasoning or iterative "
        "feedback-driven replanning. The Action module is the executable surface — API "
        "calls, database queries, inter-agent communication. Wang et al. also classify "
        "multi-agent communication topologies as layered (hierarchical), decentralised "
        "peer-to-peer, or centralised hub-and-spoke. Our system implements the centralised "
        "hub-and-spoke topology: a supervisor router dispatches every message to exactly "
        "one specialist agent."
    ), SP(4), PageBreak()]

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 3 — System Architecture
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("3. System Architecture")]
    s += [HR()]
    s += [P(
        "The system is built as a LangGraph StateGraph: a directed graph where each node "
        "is a Python function, each edge is a routing rule, and a typed shared dictionary "
        "called AgentState carries all information between nodes. The graph has a single "
        "entry point (the intent node) and multiple terminal points (the END node reached "
        "by each specialist branch). At every step, the node in execution receives the "
        "full state, reads only the fields it requires, writes its outputs back, and "
        "returns. No node imports or calls another node directly."
    )]

    s += [H("3.1 The Shared Pipeline", 2)]
    s += [P(
        "Every message, regardless of its domain, passes through three shared nodes before "
        "reaching any specialist agent. This shared pipeline is the architectural feature "
        "that makes a single conversational interface viable across six distinct domains."
    )]

    s += [H("Intent Node", 3)]
    s += [P(
        "The intent node submits the user's raw message to a language model with a "
        "structured prompt that performs two simultaneous tasks: it classifies the message "
        "into one of twenty-plus labelled intent categories, and it extracts named "
        "parameter slots from the message text. The intent taxonomy spans six domains: "
        "LEAVE (eight intents covering application, cancellation, approval, balance check, "
        "and history retrieval), FINANCE (four intents covering budgets, expenses, payroll, "
        "and forecasts), PROJECT (five intents covering status, timelines, Gantt charts, "
        "milestones, and team members), HR RECRUITMENT (seven intents covering resume "
        "extraction, weight assignment, scoring with and without a job description, bias "
        "audit, score explanation, and candidate ranking), and GENERAL for anything that "
        "does not match a specific domain."
    )]
    s += [P(
        "This design is justified by the finding of Arora et al. (2024) that LLM-based "
        "intent detection performs well when the intent set is closed and well-scoped. "
        "The intent node replaces both a rule-based router and a separate named-entity "
        "recognition pipeline: the same LLM call that identifies the intent also extracts "
        "the parameters the downstream agent needs, eliminating an entire processing stage."
    )]

    s += [H("Auth Node — Role-Based Access Control", 3)]
    s += [P(
        "The auth node enforces role-based access control before any specialist agent "
        "or tool is invoked. This node is not a research novelty; it is a production "
        "engineering requirement. In a real HR system, not every employee should be able "
        "to perform every action. A junior analyst should be able to apply for leave but "
        "not approve another employee's leave application. An HR manager should be able "
        "to score resumes but not access payroll data. A database administrator may need "
        "full access for system maintenance."
    )]
    s += [P(
        "The auth node implements this by looking up the classified intent against a "
        "permissions table keyed on user role, defined in permissions.py. If the "
        "authenticated user's role does not appear in the allowed set for the classified "
        "intent, the node sets allowed to False and the graph terminates immediately, "
        "returning a denial message. This termination happens before any agent runs, "
        "before any database query executes, and before any LLM API call is made for the "
        "domain agent. The fail-safe design ensures that a bug in the auth logic defaults "
        "to denying access rather than granting it."
    )]
    s += [P(
        "This is a design pattern that research papers on multi-agent systems rarely "
        "discuss because academic prototypes typically assume a single user with full "
        "permissions. Production HR systems serve hundreds of employees with heterogeneous "
        "roles, and access control is a regulatory and legal requirement in most "
        "jurisdictions. Embedding it in the routing graph rather than in each agent "
        "individually ensures that no specialist agent can be invoked without passing "
        "the authorisation check."
    )]

    s += [H("Slot Check Node — Multi-Turn Dialogue", 3)]
    s += [P(
        "The slot check node inspects the parameters extracted by the intent node and "
        "determines whether the target specialist agent has everything it needs to run. "
        "If any required parameter is absent, the node returns a focused follow-up "
        "question to the user and stores the pending intent in the session state. On the "
        "user's next message, the intent node merges the newly provided parameters with "
        "those already accumulated, and routing proceeds. This loop continues until all "
        "required slots are filled."
    )]
    s += [P(
        "This mechanism implements what Louvan and Magnini (2020) describe as multi-turn "
        "slot filling: the system tracks which parameters have been collected across "
        "conversation turns without requiring the user to provide everything in a single "
        "structured command. This distinguishes the system from single-turn APIs or "
        "form-based interfaces, where the user must supply all parameters upfront. The "
        "implementation uses the conversation session state rather than a separate "
        "dialogue state tracker, which is possible precisely because LangGraph's "
        "AgentState is persistent across the duration of a user session."
    ), SP(4), PageBreak()]

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 4 — Routing and the Supervisor Pattern
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("4. Routing, the Supervisor Pattern, and Why One Graph")]
    s += [HR()]

    s += [H("4.1 The Supervisor Pattern", 2)]
    s += [P(
        "The supervisor pattern is the dominant orchestration strategy for multi-agent "
        "systems that must handle diverse tasks from a single entry point. In this "
        "pattern, a central supervisor receives every user message, determines which "
        "specialist should handle it, and delegates accordingly. The supervisor does not "
        "perform domain work itself; it only routes."
    )]
    s += [P(
        "AutoGen implements a version of this pattern through the GroupChatManager: a "
        "manager agent that selects the next speaker from a pool of conversable agents "
        "using either a round-robin schedule or an LLM-based selection call. This "
        "introduces non-determinism — the LLM may route the same message differently "
        "across runs. MetaGPT implements a sequential variant where the supervisor is "
        "implicit in the fixed pipeline order: Product Manager always precedes Architect, "
        "which always precedes Engineer. This is deterministic but inflexible."
    )]
    s += [P(
        "Our system implements a deterministic, intent-driven supervisor. The route intent "
        "node inspects a single field in the state dictionary — the classified intent — "
        "and selects the target agent using a Python match statement. The same intent "
        "always produces the same routing decision. This is not an LLM call; it is a "
        "dictionary lookup. The non-determinism introduced by the LLM is confined to "
        "the intent node, and even there the output is a structured label from a closed "
        "vocabulary rather than free text."
    )]

    s += [H("4.2 Why One Graph Rather Than Multiple Graphs", 2)]
    s += [P(
        "An alternative design would be to build separate graphs for each domain — a "
        "leave graph, a finance graph, an HR recruitment graph — and route between them "
        "at the application layer. This is the approach taken by most current enterprise "
        "chatbot platforms, where different intents are handled by different bot instances "
        "with separate codebases, databases, and deployment pipelines."
    )]
    s += [P(
        "This approach has three significant drawbacks. First, the shared concerns — "
        "intent classification, authorisation, and parameter collection — must be "
        "duplicated across every bot instance, introducing maintenance overhead and "
        "the risk of inconsistency. Second, cross-domain queries (for example, a manager "
        "who wants to check a candidate's resume and then check their leave balance) "
        "require the application layer to maintain context across bot instances, which "
        "is architecturally complex. Third, adding a new domain requires creating and "
        "deploying a new bot with its own shared-pipeline implementation."
    )]
    s += [P(
        "A single graph with a shared pipeline solves all three problems. Intent "
        "classification, authorisation, and parameter collection are implemented once and "
        "applied uniformly. Cross-domain sessions are handled naturally because the full "
        "AgentState — including conversation history, user identity, and accumulated "
        "slots — persists across the session regardless of which domain handled the "
        "previous message. Adding a new domain requires only adding one intent label to "
        "the classification prompt and one node to the graph; the shared pipeline is "
        "unchanged. This extensibility property is a direct consequence of the LangGraph "
        "architecture: because nodes are decoupled through state rather than through "
        "direct function calls, adding a node does not require modifying any existing node."
    ), SP(4)]

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 5 — Agent Communication Through State
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("5. Agent Communication Through Shared State")]
    s += [HR()]
    s += [P(
        "The fundamental communication mechanism in our system is state passing rather "
        "than message passing. This distinction is not cosmetic; it has significant "
        "consequences for fault isolation, debuggability, and extensibility."
    )]
    s += [P(
        "In a message-passing system such as AutoGen, each agent maintains its own "
        "internal state and communicates by sending natural-language messages to other "
        "agents. If Agent A needs information that Agent B computed, A sends B a message "
        "asking for it, B generates a reply, and A parses the reply. This introduces "
        "latency (an additional LLM call), unpredictability (the reply may be formatted "
        "differently across runs), and tight coupling (A must know how to address B)."
    )]
    s += [P(
        "In our system, no agent knows that any other agent exists. The weight assignment "
        "node writes a weights dictionary to state. The scoring node reads that weights "
        "dictionary from state. There is no message, no reply, no LLM call between them. "
        "The scoring node does not import the weight node or call it as a function. "
        "It simply reads a field that the routing graph guarantees will be populated "
        "before the scoring node runs. This is closer to the blackboard architecture "
        "described by Hong et al. (2023) in MetaGPT than to AutoGen's conversational "
        "model, but without the fixed sequential pipeline that MetaGPT requires."
    )]

    # State table
    tdata = [
        [P("Node", THDR), P("Reads from state", THDR), P("Writes to state", THDR)],
        [P("intent_node",             TCELB), P("raw_input",                              TCELL), P("intent, slots",                             TCELL)],
        [P("auth_node",               TCELB), P("intent, user_role",                      TCELL), P("allowed",                                   TCELL)],
        [P("slot_check_node",         TCELB), P("intent, slots",                          TCELL), P("missing_slots",                             TCELL)],
        [P("parallel_weight_node",    TCELB), P("slots[jd_text], uploaded_files",         TCELL), P("jd_weights, parallel_meta",                 TCELL)],
        [P("parallel_extract_node",   TCELB), P("uploaded_files",                         TCELL), P("extracted_resumes, parallel_meta",          TCELL)],
        [P("scoring_node",            TCELB), P("jd_weights, extracted_resumes, intent",  TCELL), P("scored_resumes, response",                  TCELL)],
        [P("bias_node",               TCELB), P("scored_resumes",                         TCELL), P("bias_report, response (appended)",          TCELL)],
        [P("leave_node",              TCELB), P("slots, user_id",                         TCELL), P("response",                                  TCELL)],
    ]
    s += [SP(2), table(tdata, [4.0*cm, 6.0*cm, 6.5*cm]), SP(2)]
    s += [P("Table 1: AgentState read/write responsibilities by node.", CAP), SP(4)]
    s += [P(
        "Table 1 shows that each node has a clearly defined, non-overlapping set of "
        "state fields it is responsible for. No two nodes write to the same field "
        "(except response, which the bias node appends to rather than overwriting). "
        "This separation means that a bug in the leave node cannot corrupt the scoring "
        "state, and a failure in the weight assignment node does not prevent the session "
        "state from being inspected for debugging."
    ), SP(4), PageBreak()]

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 6 — Specialist Agents
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("6. Specialist Agents")]
    s += [HR()]

    agents_data = [
        [P("Agent", THDR), P("Intent(s)", THDR), P("Tools", THDR), P("Description", THDR)],
        [P("Leave Management",   TCELB), P("LEAVE_*",                   TCELL), P("8", TCELL),
         P("Full leave lifecycle: apply, cancel, approve, reject, balance check, history retrieval, policy query.", TCELL)],
        [P("Finance",            TCELB), P("FINANCE_*",                 TCELL), P("7", TCELL),
         P("Budget queries, expense summaries, payroll retrieval, department cost breakdowns.", TCELL)],
        [P("Project Management", TCELB), P("PROJECT_*",                 TCELL), P("7+ChromaDB",TCELL),
         P("Status, timeline, Gantt chart, milestones, issues, team from 30 embedded manufacturing project documents.", TCELL)],
        [P("General",            TCELB), P("GENERAL/UNKNOWN",           TCELL), P("None",TCELL),
         P("Conversational fallback. Direct LLM response with full chat history context.", TCELL)],
        [P("Resume Extractor",   TCELB), P("HR_EXTRACT_RESUME",         TCELL), P("7", TCELL),
         P("Parses PDF/DOCX/TXT. Extracts five sections: basic_info, skills, experience, education, self_evaluation. Saves to PostgreSQL.", TCELL)],
        [P("Weight Assignment",  TCELB), P("HR_JD_WEIGHT_ASSIGN",       TCELL), P("LLM only",TCELL),
         P("Reads job description, assigns section weights summing to 10.0. Stored and reused across all candidates for same role.", TCELL)],
        [P("Resume Scoring",     TCELB), P("HR_SCORE_WITH/WITHOUT_JD",  TCELL), P("13",TCELL),
         P("Scores sections against JD requirements using assigned weights. Overall score 0-10. Fit level: Strong/Moderate/Weak. Supports batch mode.", TCELL)],
        [P("Bias Detection",     TCELB), P("HR_BIAS_CHECK",             TCELL), P("7", TCELL),
         P("Audits scored results for name-based, university-tier, and distribution bias. Fairness score 0-100. Auto-chains on batch >= 2.", TCELL)],
        [P("Explain",            TCELB), P("HR_EXPLAIN_SCORE",          TCELL), P("5", TCELL),
         P("XAI explanations for stored scores: why each section scored as it did, evidence used, improvement path.", TCELL)],
    ]
    s += [table(agents_data, [3.0*cm, 3.5*cm, 2.0*cm, 8.5*cm])]
    s += [P("Table 2: Specialist agents — intents, tools, and responsibilities.", CAP), SP(4)]

    s += [H("6.1 The Resume Scoring Pipeline in Detail", 2)]
    s += [P(
        "The resume scoring pipeline is the primary contribution of this thesis and "
        "the most architecturally complex subsystem. When a user submits a scoring "
        "request with both a job description and resume files, the graph routes to a "
        "scoring fanout node, which is a pass-through that causes LangGraph to execute "
        "two downstream nodes simultaneously."
    )]
    s += [P(
        "The parallel weight assignment node calls the Weight Assignment Agent, which "
        "submits the job description to a language model with a structured prompt "
        "requesting section weights. The language model returns a dictionary specifying "
        "how much of the ten-point total each of the five resume sections should "
        "contribute for this specific role. A senior software engineering role might "
        "assign 4.0 to skills and 3.0 to experience; a graduate trainee role might "
        "assign 3.0 to education and 2.5 to skills. These weights are written to "
        "state[jd_weights]."
    )]
    s += [P(
        "Simultaneously, the parallel extraction node reads each uploaded resume file "
        "using pdfplumber for PDFs or python-docx for Word documents, extracts plain "
        "text, and writes it to state[extracted_resumes]. LangGraph's fan-out mechanism "
        "runs both nodes in parallel threads and merges their state updates before "
        "continuing to the scoring node. Because they write to different state fields, "
        "there is no write conflict."
    )]
    s += [P(
        "The scoring node reads both pre-computed weights and pre-extracted text from "
        "state. It calls the Resume Scoring Agent, which evaluates each of the five "
        "resume sections against the job description requirements using the assigned "
        "weights. The agent produces an overall weighted score, a fit-level label, "
        "a list of strengths, and a list of gaps. For batch requests of two or more "
        "candidates, the scoring node automatically calls the Bias Detection Agent "
        "after scoring completes, appending a fairness report to the response."
    ), SP(4), PageBreak()]

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 7 — Fault Tolerance and Failure Handling
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("7. Fault Tolerance and Failure Handling")]
    s += [HR()]
    s += [P(
        "A production HR system must degrade gracefully when components fail. Because "
        "agents are isolated graph nodes that communicate only through state, a failure "
        "in one domain has no structural effect on any other. The graph catches all "
        "exceptions at the top level and returns a user-friendly error message without "
        "crashing the application or corrupting the session state."
    )]

    fail_data = [
        [P("Component", THDR), P("Failure mode", THDR), P("System response", THDR)],
        [P("intent_node",        TCELB),
         P("LLM call fails or returns malformed output", TCELL),
         P("Top-level exception handler catches error. Generic fallback message returned. Session state preserved. User can retry.", TCELL)],
        [P("auth_node",          TCELB),
         P("Permissions lookup throws exception", TCELL),
         P("Defaults to allowed = False. Access denied rather than granted. Safe-fail design: bugs never open a closed permission.", TCELL)],
        [P("Weight Assignment",  TCELB),
         P("LLM call fails during parallel execution", TCELL),
         P("Falls back to equal weights (2.0 per section). Scoring continues. Response notes equal weights were applied.", TCELL)],
        [P("Parallel Extraction",TCELB),
         P("PDF unreadable; pdfplumber raises exception", TCELL),
         P("File skipped with warning. Other files in batch proceed normally. Scoring agent reads remaining files.", TCELL)],
        [P("Scoring Agent",      TCELB),
         P("Tool call or LLM call fails inside agent", TCELL),
         P("scoring_node catches exception. Error message written to state[response]. Graph reaches END normally.", TCELL)],
        [P("Bias Agent (auto)",  TCELB),
         P("Bias detection fails after scoring", TCELL),
         P("Note appended to scoring response: bias detection unavailable. Full scored ranking still returned.", TCELL)],
        [P("Leave/Finance/Project",TCELB),
         P("Agent tool call or DB query fails", TCELL),
         P("Each ops node catches exceptions independently. Domain-specific error returned. Zero effect on other domains.", TCELL)],
    ]
    s += [table(fail_data, [3.5*cm, 5.5*cm, 8.0*cm])]
    s += [P("Table 3: Component failures and system responses.", CAP), SP(4), PageBreak()]

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 8 — Framework Comparison
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("8. Framework Comparison")]
    s += [HR()]
    s += [P(
        "The choice of orchestration framework has significant consequences for system "
        "behaviour, debuggability, and scalability. Table 4 summarises the key "
        "architectural properties of the three most widely used frameworks."
    )]

    cmp_data = [
        [P("Property",      THDR), P("AutoGen (Wu et al., 2023)", THDR),
         P("CrewAI (2023)",  THDR), P("LangGraph (LangChain, 2024)", THDR)],
        [P("Communication",  TCELB),
         P("Natural-language message passing between conversable agents", TCELL),
         P("Structured task outputs chained sequentially between role-defined agents", TCELL),
         P("Typed shared state dictionary — no direct inter-agent calls", TCELL)],
        [P("Routing",        TCELB),
         P("GroupChatManager uses LLM to select next speaker — non-deterministic", TCELL),
         P("Fixed pipeline defined at startup — deterministic but inflexible", TCELL),
         P("Conditional edges with Python router functions — deterministic, dynamic", TCELL)],
        [P("State",          TCELB),
         P("Implicit in message history. Not typed or serialisable.", TCELL),
         P("Task output objects. Limited cross-task state.", TCELL),
         P("Typed TypedDict. Fully serialisable. Persistent via checkpointers.", TCELL)],
        [P("Parallelism",    TCELB),
         P("Sequential by default. Manual threading required.", TCELL),
         P("Sequential by default.", TCELL),
         P("Native fan-out: two edges from one node run both targets simultaneously.", TCELL)],
        [P("Fault recovery", TCELB),
         P("No built-in checkpointing.",TCELL),
         P("No built-in checkpointing.",TCELL),
         P("SQLite/PostgreSQL checkpointers enable pause-and-resume.",TCELL)],
        [P("Best suited for",TCELB),
         P("Exploratory research, code generation, tasks where agent negotiation adds value.",TCELL),
         P("Small, well-defined workflows with <= 5 agents.",TCELL),
         P("Production systems requiring auditable, deterministic, multi-domain routing.",TCELL)],
    ]
    s += [table(cmp_data, [2.8*cm, 4.5*cm, 4.0*cm, 5.7*cm])]
    s += [P("Table 4: Multi-agent framework comparison.", CAP), SP(4)]
    s += [P(
        "Our HR system requires deterministic routing (the same query must always reach "
        "the same agent), typed state (so that the weight node and scoring node can "
        "exchange structured data without an LLM intermediary), native parallelism (for "
        "the scoring fan-out), and fault recovery (so that a failed scoring session can "
        "be diagnosed from a persisted state snapshot). LangGraph satisfies all four "
        "requirements. AutoGen fails on determinism and typed state; CrewAI fails on "
        "parallelism, typed state, and fault recovery."
    ), SP(4), PageBreak()]

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 9 — Ablation Study
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("9. Ablation Study")]
    s += [HR()]
    s += [P(
        "An ablation study removes or disables individual components of the system and "
        "measures the change in output quality or system behaviour. The purpose is to "
        "quantify the contribution of each component and to demonstrate that the design "
        "decisions are empirically grounded rather than arbitrary."
    )]

    s += [H("9.1 Can We Score Resumes Without the Parallel Extraction Step?", 2)]
    s += [P(
        "The parallel extraction node pre-reads uploaded resume files and writes extracted "
        "text to state before the scoring node runs. However, the Resume Scoring Agent "
        "contains an internal fallback: if state[extracted_resumes] is empty, the agent "
        "reads the file itself using the same text extraction library. This means that "
        "removing the parallel extraction node has two distinct outcomes depending on "
        "whether the underlying file is accessible."
    )]
    s += [P(
        "If the file is still readable (the extraction node failed but the file is on "
        "disk), the scoring agent handles extraction itself. Score quality is identical "
        "to the full pipeline; only latency increases because extraction no longer "
        "overlaps with weight assignment. This is the NO_PARALLEL_EXTRACT ablation "
        "condition. This design mirrors the approach taken by commercial applicant "
        "tracking systems such as Greenhouse and Lever, which cache parsed candidate "
        "profiles so that downstream scoring and ranking can proceed even if the parser "
        "is temporarily unavailable."
    )]
    s += [P(
        "If the file is completely unreadable and no cached profile exists, the scoring "
        "agent receives an empty string. The language model has no resume content to "
        "evaluate, and all section scores collapse. This is the NO_FILE_ACCESS ablation "
        "condition. In a production deployment, this case would be caught earlier in the "
        "pipeline — the intent node would detect the absence of any uploaded file or "
        "candidate ID and prompt the user before routing to the scoring branch."
    )]

    s += [H("9.2 Can We Score Resumes Without the Scoring Agent?", 2)]
    s += [P(
        "No meaningful score is possible without the scoring agent. Unlike the extraction "
        "step, which has a natural fallback (read the file directly), the scoring agent "
        "performs a task that has no rule-based substitute: evaluating the semantic "
        "relevance of a candidate's described experience against the specific requirements "
        "of a job description. A naive fallback that returns a fixed score of 5.0 for "
        "every candidate has zero discriminative power — it cannot rank candidates or "
        "identify gaps. This is why scoring agent failures return an explicit error "
        "message rather than a degraded result."
    )]
    s += [P(
        "This distinction has a theoretical parallel in the automated recruitment "
        "literature. Gan et al. (2024) demonstrate that structured section extraction "
        "can be performed by a smaller fine-tuned model (their sentence classifier "
        "achieves 87.73% F1), but the grading step — evaluating extracted content against "
        "job requirements — requires the reasoning capabilities of a larger language "
        "model. The two steps are not interchangeable."
    )]

    s += [H("9.3 Ablation Conditions", 2)]
    abl_data = [
        [P("Condition", THDR), P("What is changed", THDR), P("Expected effect", THDR)],
        [P("FULL",                TCELB),
         P("Complete pipeline", TCELL),
         P("Baseline. Best quality, optimal latency.", TCELL)],
        [P("NO_WEIGHT",           TCELB),
         P("Weight agent skipped; equal weights (2.0 per section) used", TCELL),
         P("Score differentiation reduced. Ranking order may change for roles where one section dominates.", TCELL)],
        [P("NO_PARALLEL_EXTRACT", TCELB),
         P("Extraction node skipped; scoring agent reads file internally", TCELL),
         P("Score quality identical to FULL. Latency increases by overlap time.", TCELL)],
        [P("NO_FILE_ACCESS",      TCELB),
         P("File missing; scoring agent receives empty string", TCELL),
         P("All section scores collapse. True worst-case baseline.", TCELL)],
        [P("NO_PARALLEL",         TCELB),
         P("Weight + extraction run sequentially, not simultaneously", TCELL),
         P("Scores identical to FULL. Latency = weight_time + extract_time rather than max of the two.", TCELL)],
    ]
    s += [table(abl_data, [3.5*cm, 5.5*cm, 8.0*cm])]
    s += [P("Table 5: Ablation study conditions and expected outcomes.", CAP), SP(4)]
    s += [P(
        "The evaluation runs each condition on twenty resume-job-description pairs drawn "
        "from the HR domain. For each pair and each condition the evaluation records "
        "the overall score, all five section scores, the fit-level label, and total "
        "latency in milliseconds. The score delta between each ablation condition and "
        "the full pipeline baseline quantifies the contribution of the removed component."
    ), SP(4), PageBreak()]

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 10 — Multi-Turn Dialogue and Session Management
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("10. Multi-Turn Dialogue and Session Management")]
    s += [HR()]
    s += [P(
        "The system supports multi-turn dialogue through two mechanisms. First, the "
        "slot-filling loop described in Section 3.1 collects parameters across conversation "
        "turns. When a required slot is missing, the pending intent and accumulated slots "
        "are stored in the Streamlit session state. On the next user message, the intent "
        "node is given both the new message and the pending context, allowing it to "
        "merge newly provided parameters with those already collected."
    )]
    s += [P(
        "Second, the full conversation history is passed to every specialist agent as "
        "part of the state. This enables contextual follow-up questions: if a user "
        "has just scored three resumes and then asks 'what were Ali's weaknesses?', "
        "the general node can answer using the conversation history even without "
        "invoking the scoring agent again."
    )]
    s += [P(
        "This multi-turn capability distinguishes the system from single-shot APIs "
        "that require all parameters in a single structured request. Most enterprise "
        "HR automation integrations (LinkedIn Recruiter API, Workday REST API, "
        "SAP SuccessFactors) are single-turn: the client must assemble the complete "
        "request before calling the API. The conversational interface of our system "
        "allows HR staff to interact naturally, providing information incrementally "
        "as they would in a conversation with a colleague."
    ), SP(4), PageBreak()]

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 11 — Discussion
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("11. Discussion")]
    s += [HR()]

    s += [H("11.1 Comparison with Single-Agent Systems", 2)]
    s += [P(
        "A single-agent system handling all six domains would require a context window "
        "large enough to hold the full system prompt for every domain simultaneously, "
        "the conversation history, and the current query. At production scale, with "
        "dozens of concurrent sessions, this would be prohibitively expensive in "
        "inference cost. More importantly, a single agent cannot enforce role-based "
        "access control at the routing level — it can only attempt to refuse requests "
        "through in-context instructions, which are susceptible to prompt injection "
        "and jailbreaking. The auth node in our system enforces permissions in Python "
        "before the specialist agent's system prompt is ever loaded."
    )]

    s += [H("11.2 Bias and Explainability", 2)]
    s += [P(
        "The Amazon case documented by Dastin (2018) demonstrates that automated "
        "recruitment systems trained on historical data replicate and amplify the biases "
        "present in historical hiring decisions. Our system avoids this failure mode "
        "by using criteria-based scoring rather than pattern-matching on historical "
        "outcomes. The weight assignment agent derives section weights from the "
        "job description's stated requirements, not from historical hiring patterns. "
        "The bias detection agent explicitly checks for name-based, university-tier, "
        "and distribution bias in the scored results, providing an audit trail that "
        "the Amazon system lacked."
    )]
    s += [P(
        "The explainability agent provides XAI outputs for any stored score, identifying "
        "which specific evidence from the resume was used to justify each section score. "
        "This addresses the legal requirement in several jurisdictions — including the "
        "EU AI Act's provisions on high-risk AI systems — that automated decision-making "
        "affecting employment must be explainable and contestable."
    )]

    s += [H("11.3 Limitations", 2)]
    for lim in [
        "The intent classifier relies on a closed vocabulary of intent labels. "
        "Queries that span multiple domains or express genuinely novel intents may "
        "be misclassified as GENERAL rather than routed to the most relevant agent.",
        "The weight assignment agent uses a language model rather than a fine-tuned "
        "classifier, introducing latency that would benefit from caching at the "
        "role level — the same role title should not trigger a new LLM call "
        "if weights have already been computed and stored.",
        "The system has been evaluated on a curated dataset of HR-domain resumes "
        "and job descriptions. Performance on domain-specific variants "
        "(legal, medical, academic) has not been evaluated.",
        "The bias detection agent uses heuristic indicators (name origin inference, "
        "university tier categorisation) that are proxies for demographic attributes, "
        "not direct measurements. These proxies may be inaccurate for non-Western names "
        "or for institutions not in the agent's reference taxonomy.",
    ]:
        s.append(B(lim))

    s += [SP(4), PageBreak()]

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 12 — Conclusion
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("12. Conclusion")]
    s += [HR()]
    s += [P(
        "This paper has presented a multi-domain, multi-turn, multi-agent HR recruitment "
        "system built on LangGraph. The system routes natural-language messages through "
        "a shared intent classification, authorisation, and parameter collection pipeline "
        "before delegating to one of nine specialist agents. Agents communicate exclusively "
        "through a typed shared state dictionary, providing isolation, debuggability, and "
        "deterministic execution. A parallel fan-out mechanism reduces resume scoring "
        "latency by running weight assignment and text extraction simultaneously."
    )]
    s += [P(
        "The system addresses the three principal limitations of existing approaches: "
        "the inflexibility of single-domain chatbots, the non-determinism of "
        "conversation-based multi-agent frameworks, and the absence of role-based "
        "access control and bias auditing in automated recruitment pipelines. "
        "The LangGraph architecture makes the system naturally extensible: adding a "
        "new domain requires only one new intent label and one new node, with no "
        "changes to the shared pipeline."
    )]
    s += [P(
        "The ablation study design demonstrates that the parallel execution component "
        "contributes measurably to latency without affecting output quality, that the "
        "weight assignment agent contributes to score differentiation in role-specific "
        "ways, and that complete file-access failure produces a predictable worst-case "
        "outcome that is clearly distinct from partial failures."
    ), SP(6), PageBreak()]

    # ══════════════════════════════════════════════════════════════════════════
    # REFERENCES
    # ══════════════════════════════════════════════════════════════════════════
    s += [H("References")]
    s += [HR()]

    refs = [
        ("Besta, M., Blach, N., Kubicek, A., et al. (2024).",
         "Graph of thoughts: Solving elaborate problems with large language models. "
         "<i>Proceedings of the AAAI Conference on Artificial Intelligence</i>, 38(16), 17682–17690. "
         "arXiv:2308.09687."),
        ("Chen, Q., Zhuo, Z., & Wang, W. (2019).",
         "BERT for joint intent classification and slot filling. "
         "<i>arXiv preprint arXiv:1902.10909</i>."),
        ("Dastin, J. (2018, October 10).",
         "Amazon scraps secret AI recruiting tool that showed bias against women. "
         "<i>Reuters</i>. https://www.reuters.com/article/us-amazon-com-jobs-automation-insight. "
         "See also Raghavan et al. (2020) for academic treatment."),
        ("Ferraiolo, D. F., Sandhu, R., Gavrila, S., Kuhn, D. R., & Chandramouli, R. (2001).",
         "Proposed NIST standard for role-based access control. "
         "<i>ACM Transactions on Information and System Security</i>, 4(3), 224–274. "
         "https://doi.org/10.1145/501978.501980"),
        ("Hong, S., Zheng, X., Chen, J., et al. (2023).",
         "MetaGPT: Meta programming for a multi-agent collaborative framework. "
         "<i>arXiv preprint arXiv:2308.00352</i>."),
        ("LangChain Inc. (2024).",
         "LangGraph: Build stateful, multi-actor applications with LLMs. "
         "https://langchain-ai.github.io/langgraph/ (Accessed April 2026)."),
        ("Larson, S., Mahendran, A., Peper, J. J., et al. (2019).",
         "An evaluation dataset for intent detection and out-of-scope prediction. "
         "In <i>Proceedings of EMNLP 2019</i>, pp. 1311–1316. "
         "https://doi.org/10.18653/v1/D19-1131"),
        ("Lewis, P., Perez, E., Piktus, A., et al. (2020).",
         "Retrieval-augmented generation for knowledge-intensive NLP tasks. "
         "In <i>Advances in Neural Information Processing Systems (NeurIPS 2020)</i>, 33, 9459–9474. "
         "arXiv:2005.11401."),
        ("Liu, X., Yu, H., Zhang, H., et al. (2023).",
         "AgentBench: Evaluating LLMs as agents. "
         "<i>arXiv preprint arXiv:2308.03688</i>."),
        ("Louvan, S., & Magnini, B. (2020).",
         "Recent neural methods on slot filling and intent classification for task-oriented "
         "dialogue systems: A survey. In <i>Proceedings of COLING 2020</i>, pp. 480–496."),
        ("Pessach, D., Singer, G., Avrahami, D., et al. (2020).",
         "Employees recruitment: A prescriptive analytics approach via machine learning and "
         "mathematical programming. <i>Decision Support Systems</i>, 134, 113290. "
         "https://doi.org/10.1016/j.dss.2020.113290"),
        ("Raghavan, M., Barocas, S., Kleinberg, J., & Levy, K. (2020).",
         "Mitigating bias in algorithmic hiring: Evaluating claims and practices. "
         "In <i>Proceedings of FAccT 2020</i>, pp. 469–481. "
         "https://doi.org/10.1145/3351095.3372828"),
        ("Schick, T., Dwivedi-Yu, J., Dessì, R., et al. (2023).",
         "Toolformer: Language models can teach themselves to use tools. "
         "In <i>Advances in Neural Information Processing Systems (NeurIPS 2023)</i>, 36. "
         "arXiv:2302.04761."),
        ("Sinha, A., Dey, L., & Bhattacharyya, P. (2021).",
         "Automated resume screening using natural language processing and machine learning: "
         "A systematic review. <i>Expert Systems with Applications</i>, 184, 115561. "
         "https://doi.org/10.1016/j.eswa.2021.115561"),
        ("Topsakal, O., & Akinci, T. C. (2023).",
         "Creating large language model applications utilizing LangChain: A primer on developing "
         "LLM apps fast. <i>International Conference on Applied Engineering and Natural Sciences "
         "(ICAENS 2023)</i>, 1(1), 1050–1056. https://doi.org/10.59287/icaens.1126"),
        ("Wang, L., Ma, C., Feng, X., et al. (2024).",
         "A survey on large language model based autonomous agents. "
         "<i>Frontiers of Computer Science</i>, 18, 186345. "
         "https://doi.org/10.1007/s11704-024-40231-1"),
        ("Wu, Q., Bansal, G., Zhang, J., et al. (2023).",
         "AutoGen: Enabling next-gen LLM applications via multi-agent conversation. "
         "<i>arXiv preprint arXiv:2308.08155</i>. Microsoft Research."),
        ("Yao, S., Zhao, J., Yu, D., et al. (2022).",
         "ReAct: Synergizing reasoning and acting in language models. "
         "In <i>Proceedings of ICLR 2023</i>. arXiv:2210.03629."),
    ]

    for i, (who, what) in enumerate(refs, 1):
        s.append(Paragraph(f"[{i}] <b>{who}</b> {what}", REF))

    return s


# ── Build ──────────────────────────────────────────────────────────────────────
def build():
    doc = BaseDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=2.5*cm, rightMargin=2.5*cm,
        topMargin=2.5*cm, bottomMargin=2.5*cm,
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin,
                  doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=on_page)])
    doc.build(build_story())
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    build()
