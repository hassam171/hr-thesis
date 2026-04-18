"""
generate_project_pdf.py
3-page professional thesis report — plain, crisp, no clutter.

Page 1: System overview · Why multi-agent · Why LangGraph
Page 2: Framework comparison · Shared pipeline agents
Page 3: HR Resume Pipeline agents

Run: python scripts/tools/generate_project_pdf.py
Saves: project_overview.pdf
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

# ── Palette (minimal) ──────────────────────────────────────────────────────────
NAVY   = colors.HexColor("#1A237E")
DKGRN  = colors.HexColor("#1B5E20")
DKTEAL = colors.HexColor("#004D40")
DKRED  = colors.HexColor("#B71C1C")
SLATE  = colors.HexColor("#37474F")
BLACK  = colors.HexColor("#212121")
DGREY  = colors.HexColor("#555555")
LGREY  = colors.HexColor("#F5F5F5")
MGREY  = colors.HexColor("#E0E0E0")
WHITE  = colors.white
LNAV   = colors.HexColor("#E8EAF6")
LGRN   = colors.HexColor("#E8F5E9")
LTEL   = colors.HexColor("#E0F2F1")


# ── Styles ─────────────────────────────────────────────────────────────────────
def s(name, **kw):
    return ParagraphStyle(name, **kw)

TITLE = s("title", fontName="Helvetica-Bold", fontSize=18, leading=24,
          textColor=WHITE, alignment=TA_CENTER)
SUTITLE = s("sub", fontName="Helvetica", fontSize=10, leading=14,
            textColor=colors.HexColor("#BBDEFB"), alignment=TA_CENTER)
PG_HDR = s("pghdr", fontName="Helvetica-Bold", fontSize=13, leading=17,
           textColor=WHITE, alignment=TA_LEFT, leftIndent=6)
SEC = s("sec", fontName="Helvetica-Bold", fontSize=11, leading=15,
        textColor=NAVY, spaceBefore=8, spaceAfter=3)
BODY = s("body", fontName="Helvetica", fontSize=9, leading=13,
         textColor=BLACK, alignment=TA_JUSTIFY, spaceAfter=5)
BUL = s("bul", fontName="Helvetica", fontSize=9, leading=13,
        textColor=BLACK, leftIndent=14, firstLineIndent=-10, spaceAfter=3)
THDR = s("thdr", fontName="Helvetica-Bold", fontSize=8.5, leading=11,
         textColor=WHITE, alignment=TA_CENTER)
TCELL = s("tcell", fontName="Helvetica", fontSize=8, leading=11,
          textColor=BLACK, alignment=TA_LEFT)
TCELL_B = s("tcellb", fontName="Helvetica-Bold", fontSize=8, leading=11,
            textColor=DKGRN, alignment=TA_LEFT)
AHDR = s("ahdr", fontName="Helvetica-Bold", fontSize=9.5, leading=13,
         textColor=WHITE)
ABODY = s("abody", fontName="Helvetica", fontSize=8.5, leading=12,
          textColor=BLACK, alignment=TA_JUSTIFY)
ATRIG = s("atrig", fontName="Helvetica-Oblique", fontSize=8, leading=11,
          textColor=DGREY)
ATOOLS = s("atools", fontName="Helvetica-Bold", fontSize=8, leading=11,
           textColor=DGREY)


def P(txt, style=BODY):  return Paragraph(txt, style)
def H(txt):              return Paragraph(txt, SEC)
def B(txt):              return Paragraph(f"&#8226;&nbsp; {txt}", BUL)
def SP(mm_h=4):          return Spacer(1, mm_h * mm)
def HR(c=NAVY):
    return HRFlowable(width="100%", thickness=0.8, color=c,
                      spaceBefore=4, spaceAfter=5)


def page_band(text, color=NAVY):
    t = Table([[P(text, PG_HDR)]], colWidths=[17 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), color),
        ("TOPPADDING",    (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
    ]))
    return t


def agent(title, trigger, tools, desc, hdr_color, bg_color):
    """One compact agent block — header strip + body row."""
    hdr = Table(
        [[P(title, AHDR),
          P(f"Trigger: {trigger}", ATRIG)]],
        colWidths=[5 * cm, 12 * cm])
    hdr.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), hdr_color),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 7),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))
    body = Table(
        [[P(f"<b>Tools:</b> {tools}", ATOOLS),
          P(desc, ABODY)]],
        colWidths=[3.5 * cm, 13.5 * cm])
    body.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), bg_color),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 7),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW",     (0, 0), (-1, -1), 0.4, MGREY),
    ]))
    return KeepTogether([hdr, body, SP(2)])


# ── Footer/header callback ────────────────────────────────────────────────────
def on_page(canvas, doc):
    canvas.saveState()
    w, _ = A4
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(DGREY)
    canvas.drawString(2 * cm, 1.2 * cm,
                      "Multi-Agent HR Recruitment System  ·  Hassam Kafeel  ·  Bahria University")
    canvas.drawRightString(w - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1
# ══════════════════════════════════════════════════════════════════════════════
def page1():
    story = []

    # Title band
    cover = Table(
        [[P("Multi-Agent HR Recruitment System", TITLE)],
         [P("MS Data Science Thesis  ·  Bahria University  ·  Hassam Kafeel", SUTITLE)]],
        colWidths=[17 * cm])
    cover.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), NAVY),
        ("TOPPADDING",    (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
    ]))
    story += [cover, SP(6)]

    # Overview
    story += [H("System Overview"), HR()]
    story += [P(
        "A unified conversational assistant that routes natural-language messages across "
        "six domains — leave management, finance, project tracking, resume extraction, "
        "weighted resume scoring, bias detection, and score explanation — through a single "
        "chat interface. Users type freely; an intent classifier determines the domain and "
        "the appropriate specialist agent handles the request without any manual navigation."
    ), SP(3)]

    # Why multi-agent
    story += [H("Why Multi-Agent?"), HR()]
    story += [
        B("<b>Specialisation.</b>  A single LLM cannot simultaneously hold deep knowledge of "
          "leave policies, JD scoring formulas, bias heuristics, and finance rules. Each agent "
          "has its own system prompt, tools, and domain context."),
        B("<b>Isolation.</b>  A failure in the Leave agent does not affect a scoring session. "
          "Agents are independent graph nodes that share state but not code."),
        B("<b>Modularity.</b>  Adding a domain requires only one new intent label and one new "
          "node. The shared pipeline — intent classification, auth check, slot filling — "
          "never changes."),
        B("<b>Parallel execution.</b>  JD weight assignment (LLM, ~4 s) and PDF text extraction "
          "(CPU, ~2 s) run simultaneously via LangGraph fan-out, reducing scoring latency."),
        SP(3),
    ]

    # Why LangGraph
    story += [H("Why LangGraph?"), HR()]
    story += [P(
        "LangGraph represents the system as a directed state graph where nodes are plain "
        "Python functions and edges are routing rules. A typed shared dictionary — "
        "<i>AgentState</i> — replaces message-passing. No agent imports or calls another; "
        "each reads its required fields from state and writes its outputs back. "
        "This gives deterministic routing, native parallel execution, and multi-turn "
        "conversation support through persistent slot accumulation across turns."
    ), SP(4)]

    # Three core concepts — simple table, no nested images
    concepts = [
        ("Nodes",
         "Python functions. Each receives the full state dict, reads what it needs, "
         "writes its results, and returns. No class hierarchy. No agent imports another."),
        ("Branches",
         "Conditional edges route every message to exactly one node. "
         "All other branches remain idle — no wasted computation."),
        ("Communication",
         "Agents share state, not messages. The weight node writes "
         "<i>state[\"jd_weights\"]</i>; the scoring node reads it. "
         "No direct call or import between them."),
    ]

    tdata = [[P(f"<b>{t}</b>", s("ch", fontName="Helvetica-Bold", fontSize=9,
                                   textColor=WHITE, alignment=TA_CENTER)),
              P(b, ABODY)]
             for t, b in concepts]

    colours = [NAVY, colors.HexColor("#4A148C"), DKTEAL]
    for i, (row, c) in enumerate(zip(tdata, colours)):
        ct = Table([row], colWidths=[3.0 * cm, 14.0 * cm])
        ct.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (0, 0), c),
            ("BACKGROUND",    (1, 0), (1, 0), LGREY),
            ("TOPPADDING",    (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING",   (0, 0), (-1, -1), 8),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
            ("LINEBELOW",     (0, 0), (-1, -1), 0.5, MGREY),
        ]))
        story.append(ct)

    story.append(PageBreak())
    return story


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2
# ══════════════════════════════════════════════════════════════════════════════
def page2():
    story = []

    story += [page_band("Framework Comparison  &amp;  Shared Pipeline Agents"), SP(4)]

    # Framework comparison table
    story += [H("Framework Comparison"), HR()]
    hdrs   = ["Framework", "Communication", "Routing", "Difference vs Ours"]
    rows   = [
        ["AutoGen",
         "LLMs chat in natural language",
         "Non-deterministic",
         "We use deterministic intent-driven routing"],
        ["CrewAI",
         "Pre-defined crew roles pass messages",
         "Fixed pipeline at startup",
         "We route dynamically per-message"],
        ["GPT + Tools",
         "Single LLM selects tools",
         "No routing — one model, all domains",
         "We use specialist agents per domain"],
        ["LangGraph (ours)",
         "Shared typed state dict — no agent calls another",
         "Intent classifier → graph edges",
         "Parallel fan-out, slot filling, role auth"],
    ]

    def tc(t, bold=False):
        st = TCELL_B if bold else TCELL
        return P(t, st)

    cws = [3.2 * cm, 4.0 * cm, 4.2 * cm, 5.6 * cm]
    tdata = [[P(h, THDR) for h in hdrs]]
    for i, r in enumerate(rows):
        bold = (i == len(rows) - 1)
        tdata.append([tc(c, bold) for c in r])

    tbl = Table(tdata, colWidths=cws, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND",     (0, 0), (-1, 0),    NAVY),
        ("BACKGROUND",     (0, len(rows)), (-1, len(rows)), LGRN),
        ("ROWBACKGROUNDS", (0, 1), (-1, -2),   [WHITE, LGREY]),
        ("GRID",           (0, 0), (-1, -1),   0.4, MGREY),
        ("BOX",            (0, 0), (-1, -1),   0.8, NAVY),
        ("TOPPADDING",     (0, 0), (-1, -1),   5),
        ("BOTTOMPADDING",  (0, 0), (-1, -1),   5),
        ("LEFTPADDING",    (0, 0), (-1, -1),   6),
        ("VALIGN",         (0, 0), (-1, -1),   "TOP"),
    ]))
    story += [tbl, SP(5)]

    # Shared pipeline explanation
    story += [H("Shared Pipeline Agents"), HR()]
    story += [P(
        "Every message — regardless of domain — passes through three shared nodes before "
        "any specialist agent runs."
    ), SP(2)]

    pipeline_agents = [
        ("intent_node",
         "All messages",
         "—",
         "Sends the user message to an LLM that (a) classifies it into one of 20+ intent "
         "categories and (b) extracts named parameter slots such as role_title, jd_text, or "
         "leave_type. This single node replaces both a rule-based router and manual parameter "
         "parsing. Without it, a multi-domain system cannot determine which specialist to invoke.",
         NAVY, LNAV),

        ("auth_node",
         "All messages",
         "—",
         "Looks up the classified intent against a permissions table keyed on user role. "
         "If the role is not permitted, sets allowed=False and the graph exits to END "
         "before any agent or tool is called. Example: scoring intents are restricted to "
         "HR and DBA roles; leave approval is restricted to managers.",
         NAVY, LNAV),

        ("slot_check_node",
         "All messages",
         "—",
         "Verifies that all parameters required by the target agent are present in state. "
         "If any are missing, returns a focused follow-up question and stores the pending "
         "intent for the next turn. This multi-turn loop continues until all slots are "
         "filled, enabling natural conversational parameter collection.",
         NAVY, LNAV),
    ]

    for title, trigger, tools, desc, hc, bc in pipeline_agents:
        story.append(agent(title, trigger, tools, desc, hc, bc))

    SP(3)

    # Ops agents
    story += [H("Ops Agents"), HR(colors.HexColor("#4E342E"))]

    ops = [
        ("Leave Management Agent", "LEAVE_*  (apply, cancel, approve, reject, balance, history)",
         "8 tools",
         "Manages the full leave lifecycle: date validation, balance checking, approval hierarchy "
         "enforcement, and persistence to the PostgreSQL leave_requests table.",
         colors.HexColor("#4E342E"), colors.HexColor("#EFEBE9")),

        ("Finance Agent", "FINANCE_*  (budget, expenses, payroll, forecast)",
         "7 tools",
         "Answers budget and payroll queries, generates expense summaries, and retrieves "
         "department cost breakdowns. Restricted to Finance and DBA roles.",
         colors.HexColor("#4E342E"), colors.HexColor("#EFEBE9")),

        ("Project Management Agent", "PROJECT_*  (status, timeline, Gantt, milestones, issues, team)",
         "7 tools + ChromaDB",
         "Retrieves project data from 30 manufacturing documents embedded in ChromaDB. "
         "Semantic vector search locates projects by name or partial ID. Tools cover "
         "status, timeline, Gantt chart, milestones, team, issues, and financials.",
         colors.HexColor("#4E342E"), colors.HexColor("#EFEBE9")),

        ("General Node", "GENERAL_QUERY  /  UNKNOWN",
         "No tools",
         "Conversational fallback for greetings and off-topic queries. "
         "Passes the message directly to the LLM with full chat history as context.",
         SLATE, LGREY),
    ]

    for title, trigger, tools, desc, hc, bc in ops:
        story.append(agent(title, trigger, tools, desc, hc, bc))

    story.append(PageBreak())
    return story


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3
# ══════════════════════════════════════════════════════════════════════════════
def page3():
    story = []

    story += [page_band("HR Resume Pipeline  —  Main Contribution", DKGRN), SP(4)]

    story += [P(
        "The HR resume pipeline is the primary research contribution. "
        "Five specialist agents cover the full recruitment cycle. "
        "The scoring branch uses LangGraph parallel fan-out to run weight "
        "assignment and text extraction simultaneously, then feeds both "
        "outputs into the scoring agent."
    ), SP(3)]

    # Parallel flow — plain text table (no matplotlib image)
    story += [H("Scoring Branch — Parallel Execution"), HR(DKTEAL)]
    flow = [
        ["HR_SCORE_* intent  →  scoring_fanout  (pass-through node)"],
        ["parallel_weight_node\n(LLM assigns section weights, ~4 s)",
         "run simultaneously",
         "parallel_extract_node\n(PDF / DOCX text extraction, ~2 s)"],
        ["scoring_node  —  reads pre-computed weights + extracted text from state"],
        ["bias_node  —  auto-chained when batch ≥ 2 candidates"],
        ["END  —  state[\"response\"] returned to UI"],
    ]

    def fc(t, bg=LGREY, tc=BLACK, bold=False):
        fn = "Helvetica-Bold" if bold else "Helvetica"
        return Table([[P(t, s("f", fontName=fn, fontSize=8.5, leading=12,
                              textColor=tc, alignment=TA_CENTER))]],
                     style=TableStyle([
                         ("BACKGROUND",    (0, 0), (-1, -1), bg),
                         ("TOPPADDING",    (0, 0), (-1, -1), 5),
                         ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                         ("BOX",           (0, 0), (-1, -1), 0.6, MGREY),
                     ]))

    f_tbl = Table([
        [fc("HR_SCORE_* intent  →  scoring_fanout", LNAV, NAVY, True)],
        [Table([[fc("parallel_weight_node\nLLM assigns weights (~4 s)", LTEL, DKTEAL, True),
                 P("simultaneous", s("sim", fontName="Helvetica-Oblique", fontSize=8,
                                     textColor=DGREY, alignment=TA_CENTER)),
                 fc("parallel_extract_node\nPDF / DOCX extraction (~2 s)", LTEL, DKTEAL, True)]],
               colWidths=[6.5 * cm, 2.5 * cm, 6.5 * cm],
               style=TableStyle([("LEFTPADDING", (0,0),(-1,-1), 0),
                                  ("RIGHTPADDING",(0,0),(-1,-1), 0)]))],
        [fc("scoring_node  —  reads pre-computed weights + extracted text from state",
            LGRN, DKGRN, True)],
        [fc("bias_node  —  auto-chained, runs only when batch ≥ 2 candidates",
            LTEL, DKTEAL)],
        [fc("END  —  state[\"response\"] returned to Streamlit UI", LGREY, SLATE)],
    ], colWidths=[17 * cm])
    f_tbl.setStyle(TableStyle([
        ("TOPPADDING",    (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING",   (0, 0), (-1, -1), 0),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 0),
    ]))
    story += [f_tbl, SP(5)]

    # HR agents
    story += [H("Resume Pipeline Agents"), HR(DKGRN)]

    hr = [
        ("Resume Extractor Agent", "HR_EXTRACT_RESUME",
         "7 tools",
         "Parses PDF, DOCX, and TXT resumes. Detects and extracts five standard sections: "
         "basic_info, skills, experience, education, and self_evaluation. Saves the "
         "structured profile to PostgreSQL for use in subsequent scoring sessions.",
         DKGRN, LGRN),

        ("Weight Assignment Agent",
         "HR_JD_WEIGHT_ASSIGN  /  parallel_weight_node during scoring",
         "LLM — no tool calls",
         "Reads a job description and assigns section weights summing to 10.0. Weights "
         "are stored and reused across all candidates for the same role. Falls back to "
         "equal weights (2.0 each) when no JD is provided.",
         DKTEAL, LTEL),

        ("Resume Scoring Agent", "HR_SCORE_WITH_JD  /  HR_SCORE_WITHOUT_JD",
         "13 tools",
         "Scores each resume section against JD requirements using assigned weights. "
         "Computes a weighted overall score (0–10), identifies strengths and gaps, and "
         "classifies fit level (Strong / Moderate / Weak). Supports single and batch modes. "
         "Batch mode ranks all candidates and triggers bias detection automatically.",
         DKGRN, LGRN),

        ("Bias Detection Agent",
         "HR_BIAS_CHECK  (standalone)  /  auto-chained after batch scoring",
         "7 tools",
         "Audits scored results for bias across candidate name, university tier, and "
         "score distribution. Produces a fairness score (0–100) with flags for specific "
         "bias indicators. Can also be called as a standalone audit on any prior batch.",
         DKTEAL, LTEL),

        ("Explain Agent", "HR_EXPLAIN_SCORE",
         "5 tools",
         "Provides XAI explanations for any stored scoring result: why each section "
         "received its score, which evidence from the resume was used, and what the "
         "candidate must demonstrate to improve. Uses original JD weights from the database.",
         DKGRN, LGRN),
    ]

    for title, trigger, tools, desc, hc, bc in hr:
        story.append(agent(title, trigger, tools, desc, hc, bc))

    story.append(PageBreak())
    return story


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Failure Handling, Agent Communication, Ablation
# ══════════════════════════════════════════════════════════════════════════════
def page4():
    story = []

    story += [page_band("Failure Handling, Agent Communication &amp; Robustness", SLATE), SP(4)]

    # ── How agents communicate ─────────────────────────────────────────────────
    story += [H("How Agents Communicate"), HR(NAVY)]
    story += [P(
        "In this system, agents do not talk to each other. They communicate exclusively "
        "through a shared typed dictionary called <b>AgentState</b>. Every node receives "
        "the full state at its entry, reads only the fields it needs, writes only its "
        "own output fields, and returns the updated state. The graph then passes the "
        "updated state to the next node automatically."
    )]
    story += [P(
        "This is fundamentally different from systems like AutoGen where LLMs send "
        "natural-language messages to each other, or CrewAI where roles hand off "
        "structured task objects. Here, no agent imports or calls another. "
        "The weight node writes <i>state[\"jd_weights\"]</i>; the scoring node reads it. "
        "They share data, not control."
    ), SP(2)]

    # State flow table — concise
    flow_rows = [
        ["intent_node",       "Writes intent, slots"],
        ["auth_node",         "Reads intent, user_role  →  writes allowed"],
        ["slot_check_node",   "Reads slots, intent  →  writes missing_slots"],
        ["parallel_weight",   "Reads slots[jd_text]  →  writes jd_weights"],
        ["parallel_extract",  "Reads uploaded_files  →  writes extracted_resumes"],
        ["scoring_node",      "Reads jd_weights, extracted_resumes  →  writes scored_resumes, response"],
        ["bias_node",         "Reads scored_resumes  →  appends to response, writes bias_report"],
    ]

    def trow(a, b, i):
        bg = LGREY if i % 2 == 0 else colors.white
        return [P(f"<b>{a}</b>", TCELL_B), P(b, TCELL)], bg

    tdata = [[P("Node", THDR), P("State interaction", THDR)]]
    ts    = [TableStyle([("BACKGROUND", (0,0),(-1,0), NAVY),
                          ("GRID", (0,0),(-1,-1), 0.4, MGREY),
                          ("BOX",  (0,0),(-1,-1), 0.8, NAVY),
                          ("TOPPADDING",    (0,0),(-1,-1), 4),
                          ("BOTTOMPADDING", (0,0),(-1,-1), 4),
                          ("LEFTPADDING",   (0,0),(-1,-1), 6),
                          ("VALIGN", (0,0),(-1,-1), "MIDDLE")])]

    for i, (a, b) in enumerate(flow_rows):
        row, bg = trow(a, b, i)
        tdata.append(row)
        ts[0].add("BACKGROUND", (0, i+1), (-1, i+1), bg)

    flow_tbl = Table(tdata, colWidths=[4.5*cm, 12.5*cm])
    flow_tbl.setStyle(ts[0])
    story += [flow_tbl, SP(5)]

    # ── What if an agent fails ──────────────────────────────────────────────────
    story += [H("What Happens If an Agent Fails?"), HR(DKRED)]
    story += [P(
        "Because agents are isolated graph nodes and communicate only through state, "
        "a failure in one domain has no effect on any other. The graph catches exceptions "
        "at the top level and returns a user-friendly error message without crashing "
        "the application. Below are the specific failure behaviours for each critical agent."
    ), SP(2)]

    failures = [
        ("intent_node fails",
         "The graph's top-level exception handler catches the error and returns a "
         "generic fallback: <i>\"Something went wrong. Please try again.\"</i>  "
         "No routing occurs. No specialist agent is called. The session remains intact "
         "and the user can retype."),

        ("auth_node fails",
         "If the permissions check throws an exception, the system defaults to "
         "<i>allowed = False</i> — access is denied rather than granted. "
         "This is a safe-fail design: a bug in auth never opens a permission that "
         "should be closed."),

        ("Weight Assignment Agent fails during scoring",
         "parallel_weight_node catches the exception internally and immediately falls "
         "back to equal weights: 2.0 per section (five sections summing to 10.0). "
         "Scoring continues normally. The user receives scored results; the response "
         "notes that equal weights were used due to a weight assignment issue. "
         "The scoring session is not interrupted."),

        ("PDF extraction fails for one resume",
         "parallel_extract_node logs a warning and skips that file. "
         "All other resumes in the batch are processed normally. "
         "The scoring response notes which file could not be read."),

        ("Scoring Agent fails",
         "scoring_node wraps the agent call in a try/except. On failure it returns "
         "an error message in state[\"response\"]. The graph routes to END normally — "
         "no crash. The user sees: <i>\"Scoring could not be completed. Please retry.\"</i>"),

        ("Bias Agent fails during auto-chain",
         "The auto-chain call inside scoring_node is wrapped in its own try/except. "
         "If bias detection fails, a note is appended to the scoring response: "
         "<i>\"Bias detection could not be completed. You can request it manually.\"</i>  "
         "The scored ranking is still returned in full."),

        ("Leave / Finance / Project Agent fails",
         "Each ops node catches agent exceptions and writes a domain-specific error "
         "to state[\"response\"]. The graph reaches END normally. "
         "Because ops agents are entirely independent nodes, a leave failure "
         "has zero effect on scoring, finance, or any other domain."),
    ]

    for title, desc in failures:
        row = Table(
            [[P(f"<b>{title}</b>", TCELL_B), P(desc, ABODY)]],
            colWidths=[4.5*cm, 12.5*cm])
        row.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (0, 0), LGREY),
            ("TOPPADDING",    (0, 0), (-1,-1), 5),
            ("BOTTOMPADDING", (0, 0), (-1,-1), 5),
            ("LEFTPADDING",   (0, 0), (-1,-1), 7),
            ("VALIGN",        (0, 0), (-1,-1), "TOP"),
            ("LINEBELOW",     (0, 0), (-1,-1), 0.4, MGREY),
        ]))
        story.append(KeepTogether([row, SP(1)]))

    story += [SP(4)]

    # ── Ablation study ─────────────────────────────────────────────────────────
    story += [H("Ablation Study — What If We Remove One Agent?"), HR(colors.HexColor("#4A148C"))]
    story += [P(
        "An ablation study evaluates the contribution of each component by removing "
        "it and measuring the change in output quality. In this system, agents can be "
        "disabled by removing their node or bypassing their output. "
        "Each ablation changes a specific aspect of the result:"
    ), SP(2)]

    ablations = [
        ["Remove Weight Agent",
         "Falls back to equal weights (2.0 each). Scores become less JD-specific. "
         "All candidates receive scores based on generic section importance rather "
         "than the role's actual priorities. Ranking order may change significantly "
         "for roles where one section (e.g. skills for a technical role) dominates."],
        ["Remove parallel execution\n(run weight + extract sequentially)",
         "Scoring latency increases by the overlap time (~2–4 s per batch). "
         "Results are identical — only throughput is affected. "
         "This directly measures the benefit of the fan-out design."],
        ["Remove Bias Agent",
         "Scores are returned without fairness audit. "
         "Shortlisting decisions may be made without awareness of name-based or "
         "university-tier bias. Fairness score and flags are absent from the output."],
        ["Remove Explain Agent",
         "HR personnel receive a score and fit level but no rationale. "
         "Cannot justify rejection/selection decisions to candidates or auditors."],
        ["Remove intent_node\n(single-domain only)",
         "The system can no longer distinguish between leave, finance, project, "
         "and HR intents from the same input. Each message would need to be sent "
         "to the correct module manually, eliminating the unified interface."],
    ]

    hdrs = ["Ablation", "Effect on System Output"]
    abl_data = [[P(h, THDR) for h in hdrs]]
    for i, row in enumerate(ablations):
        bg = LGREY if i % 2 == 0 else colors.white
        abl_data.append([P(row[0], TCELL_B), P(row[1], TCELL)])

    abl_tbl = Table(abl_data, colWidths=[4.5*cm, 12.5*cm], repeatRows=1)
    abl_tbl.setStyle(TableStyle([
        ("BACKGROUND",     (0, 0), (-1, 0),    colors.HexColor("#4A148C")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),   [LGREY, colors.white]),
        ("GRID",           (0, 0), (-1, -1),   0.4, MGREY),
        ("BOX",            (0, 0), (-1, -1),   0.8, colors.HexColor("#4A148C")),
        ("TOPPADDING",     (0, 0), (-1, -1),   5),
        ("BOTTOMPADDING",  (0, 0), (-1, -1),   5),
        ("LEFTPADDING",    (0, 0), (-1, -1),   6),
        ("VALIGN",         (0, 0), (-1, -1),   "TOP"),
    ]))
    story += [abl_tbl]

    return story


# ── Build ──────────────────────────────────────────────────────────────────────
def build():
    out = ROOT / "project_overview.pdf"
    doc = BaseDocTemplate(
        str(out), pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2.5*cm,
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin,
                  doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=on_page)])

    story = page1() + page2() + page3() + page4()
    doc.build(story)
    print(f"Saved: {out}")


if __name__ == "__main__":
    build()
