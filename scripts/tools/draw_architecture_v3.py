"""
draw_architecture_v3.py
Two diagrams for thesis:
  architecture_flow_v3.png  — 8 explicit branches from route_intent (no hr_pipeline)
  architecture_state_v3.png — matrix: which node writes which state field

Run: python scripts/tools/draw_architecture_v3.py
"""
from __future__ import annotations
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

C_BG    = "#F0F4F8"
C_PIPE  = "#283593"
C_OPS   = "#BF360C"
C_HR    = "#1B5E20"
C_WARN  = "#B71C1C"
C_END   = "#37474F"
C_PAR   = "#006064"
C_ROUTE = "#6A1B9A"


def rbox(ax, cx, cy, w, h, text, fc, tc="white",
         fs=9.0, bold=False, z=3, alpha=0.93):
    ax.add_patch(FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.12",
        facecolor=fc, edgecolor="white", linewidth=1.8,
        alpha=alpha, zorder=z))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal",
            multialignment="center", zorder=z + 1)


def arr(ax, x1, y1, x2, y2, color="#424242", lw=1.8,
        dashed=False, rad=0.0):
    ls = (0, (5, 4)) if dashed else "solid"
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                linestyle=ls,
                                connectionstyle=f"arc3,rad={rad}"),
                zorder=10)


def end_node(ax, cx, cy, w=2.2, h=0.65):
    ax.add_patch(FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.08",
        facecolor=C_END, edgecolor="white", linewidth=1.3,
        alpha=0.92, zorder=3))
    ax.text(cx, cy, "END", ha="center", va="center",
            fontsize=9, color="white", fontweight="bold", zorder=4)


# ══════════════════════════════════════════════════════════════════════════════
# DIAGRAM 1 — ROUTING FLOW
# 8 branches, explicit fan lines, full-width boxes
# ══════════════════════════════════════════════════════════════════════════════
def make_flow():
    # Wide landscape
    fig, ax = plt.subplots(figsize=(26, 17))
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 23)
    ax.axis("off")
    ax.set_facecolor(C_BG)
    fig.patch.set_facecolor(C_BG)

    # Title
    ax.text(20, 22.5,
            "Multi-Agent HR System  —  Intent-Driven Routing",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#1a1a2e")
    ax.text(20, 22.0,
            "One message enters. Intent classifier decides. Exactly ONE branch runs. All others stay idle.",
            ha="center", va="center", fontsize=9.5, color="#555", style="italic")

    # ── Shared pipeline ─────────────────────────────────────────────────────
    CX = 20.0

    rbox(ax, CX, 21.1, 13.0, 0.82,
         "User Message  (any domain, any intent)",
         C_PIPE, fs=11, bold=True)

    arr(ax, CX, 20.69, CX, 20.07)
    rbox(ax, CX, 19.75, 15.0, 0.78,
         "intent_node  —  LLM classifies intent + extracts parameter slots",
         C_PIPE, fs=10)

    arr(ax, CX, 19.36, CX, 18.74)
    rbox(ax, CX, 18.42, 15.0, 0.74,
         "auth_node  —  checks role vs intent permissions",
         C_PIPE, fs=10)
    arr(ax, CX + 7.5, 18.42, 30.5, 18.42, color=C_WARN, lw=1.5)
    rbox(ax, 33.5, 18.42, 5.5, 0.68, "BLOCKED  ->  END", C_WARN, fs=9.5)

    arr(ax, CX, 18.05, CX, 17.44)
    rbox(ax, CX, 17.12, 15.0, 0.74,
         "slot_check_node  —  are required parameters filled?  If not -> follow-up question -> next turn",
         C_PIPE, fs=10)
    arr(ax, CX + 7.5, 17.12, 30.5, 17.12, color=C_WARN, lw=1.5)
    rbox(ax, 33.5, 17.12, 5.5, 0.68, "Follow-up -> next turn", C_WARN, fs=9.5)
    # Multi-turn loop
    ax.annotate("", xy=(CX + 5.8, 21.1), xytext=(36.3, 17.48),
                arrowprops=dict(arrowstyle="-|>", color=C_WARN, lw=1.2,
                                linestyle=(0, (4, 3)),
                                connectionstyle="arc3,rad=-0.32"),
                zorder=10)
    ax.text(38.8, 19.4, "multi-turn\nslot loop", fontsize=8.5,
            color=C_WARN, ha="center", style="italic")

    arr(ax, CX, 16.75, CX, 16.1)
    rbox(ax, CX, 15.75, 16.0, 0.78,
         "route_intent  —  reads intent, picks EXACTLY ONE branch,  all other nodes stay idle",
         C_ROUTE, fs=11, bold=True)

    # ── 8 branch nodes ───────────────────────────────────────────────────────
    # Spacing = 40/8 = 5.0  ->  centers at 2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 32.5, 37.5
    NODE_Y    = 9.8
    NODE_W    = 4.7    # nearly full slot width
    NODE_H    = 3.2    # tall — very readable
    ROUTER_Y  = 15.36  # bottom of route_intent

    branches = [
        # (center_x, color, trigger_intent, node_name, agent_description)
        ( 2.5, C_OPS, "LEAVE_*",
          "leave_node",
          "LeaveManagementAgent\n8 tools\n\napply / cancel / approve\ncheck balance / history"),

        ( 7.5, C_OPS, "FINANCE_*",
          "finance_node",
          "FinanceAgent\n7 tools\n\nbudget queries\nexpense reports / payroll"),

        (12.5, C_OPS, "PROJECT_*",
          "project_node",
          "ProjectManagementAgent\n7 tools + ChromaDB\n\nstatus / timeline / Gantt\nmilestones / issues"),

        (17.5, C_OPS, "GENERAL / UNKNOWN",
          "general_node",
          "Freeform Q&A\nDirect LLM  (no tools)\n\ngreetings / off-topic\nconversational fallback"),

        (22.5, C_HR, "HR_EXTRACT_RESUME",
          "resume_node",
          "ResumeExtractorAgent\n7 tools\n\nparse PDF / DOCX / TXT\nsave candidate profile"),

        (27.5, C_PAR, "HR_SCORE_WITH_JD\nHR_SCORE_WITHOUT_JD",
          "scoring_fanout",
          "[PARALLEL]\nweight_node + extract_node\n-> scoring_node\n-> bias_node (auto)"),

        (32.5, C_HR, "HR_BIAS_CHECK",
          "bias_node",
          "BiasAgent\n7 tools\n\nstandalone audit\nof prior scored results"),

        (37.5, C_HR, "HR_EXPLAIN_SCORE",
          "explain_node",
          "ExplainAgent\n5 tools\n\nXAI explanation\nof a saved score"),
    ]

    # Group backgrounds — stretch to edges
    ax.add_patch(FancyBboxPatch(
        (0.15, 7.4), 19.7, 5.6,
        boxstyle="round,pad=0.15",
        facecolor="#FBE9E7", edgecolor=C_OPS, linewidth=2.0,
        alpha=0.45, zorder=1))
    ax.text(10.0, 13.7, "Ops Agents",
            ha="center", fontsize=11, color=C_OPS, fontweight="bold", zorder=2)

    ax.add_patch(FancyBboxPatch(
        (20.15, 7.4), 19.7, 5.6,
        boxstyle="round,pad=0.15",
        facecolor="#E8F5E9", edgecolor=C_HR, linewidth=2.0,
        alpha=0.45, zorder=1))
    ax.text(30.0, 13.7, "Resume Pipeline  (main contribution)",
            ha="center", fontsize=11, color=C_HR, fontweight="bold", zorder=2)

    # Draw branches
    for bx, color, trigger, node_name, desc in branches:
        # Explicit line from route_intent to branch node
        arr(ax, CX, ROUTER_Y, bx, NODE_Y + NODE_H / 2, color=color, lw=1.6)

        # Trigger label near line midpoint
        mx = (CX + bx) / 2
        my = (ROUTER_Y + NODE_Y + NODE_H / 2) / 2 + 0.3
        ax.text(mx, my, trigger, ha="center", va="bottom",
                fontsize=6.8, color=color, style="italic",
                multialignment="center", zorder=11)

        # Node name header (top strip of box)
        top_strip_y = NODE_Y + NODE_H / 2 - 0.55
        ax.add_patch(FancyBboxPatch(
            (bx - NODE_W/2, NODE_Y + NODE_H/2 - 1.1), NODE_W, 1.1,
            boxstyle="round,pad=0.08",
            facecolor=color, edgecolor="white", linewidth=1.8,
            alpha=0.93, zorder=3))
        ax.text(bx, top_strip_y, node_name,
                ha="center", va="center", fontsize=9.5,
                color="white", fontweight="bold", zorder=4)

        # Agent description body
        ax.add_patch(FancyBboxPatch(
            (bx - NODE_W/2, NODE_Y - NODE_H/2), NODE_W, NODE_H - 1.1,
            boxstyle="round,pad=0.08",
            facecolor=color, edgecolor="white", linewidth=1.8,
            alpha=0.15, zorder=3))
        ax.text(bx, NODE_Y - 0.3, desc,
                ha="center", va="center", fontsize=8.0,
                color="#111", multialignment="center", zorder=4)

        # Arrow to END
        arr(ax, bx, NODE_Y - NODE_H / 2 - 0.05,
            bx, NODE_Y - NODE_H / 2 - 0.75, color=C_END, lw=1.4)
        end_node(ax, bx, NODE_Y - NODE_H / 2 - 1.12)

    # Auto-chain arrow: scoring -> bias (dashed, between nodes)
    arr(ax, 27.5 + NODE_W/2 + 0.05, NODE_Y - 0.3,
        32.5 - NODE_W/2 - 0.05, NODE_Y - 0.3,
        color=C_PAR, lw=1.4, dashed=True)
    ax.text(30.0, NODE_Y - 0.85,
            "auto-chain  (batch >= 2)",
            ha="center", fontsize=7.5, color=C_PAR, style="italic")

    # Extensibility note
    ax.text(20.0, 6.1,
            "Extensibility:  adding a new domain  =  1 new intent label  +  1 new node."
            "   Shared pipeline (intent -> auth -> slot_check) never changes.",
            ha="center", fontsize=9.5, color="#37474F", style="italic",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#EDE7F6",
                      edgecolor=C_ROUTE, linewidth=1.4, alpha=0.97))

    # Legend
    handles = [
        mpatches.Patch(color=C_PIPE,  label="Shared pipeline  (runs for every message)"),
        mpatches.Patch(color=C_ROUTE, label="route_intent  —  ONE branch runs, 7 others idle"),
        mpatches.Patch(color=C_OPS,   label="Ops agents  (leave / finance / project / general)"),
        mpatches.Patch(color=C_HR,    label="HR agents  (resume / bias / explain)"),
        mpatches.Patch(color=C_PAR,   label="Parallel scoring branch + auto-bias"),
        mpatches.Patch(color=C_WARN,  label="Early exits: blocked / missing slots / multi-turn"),
        mpatches.Patch(color=C_END,   label="END  —  state[\"response\"] returned to UI"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.0),
              fontsize=9, framealpha=0.97, title="Legend", title_fontsize=10)

    out = ROOT / "architecture_flow_v3.png"
    plt.tight_layout(pad=0.1)
    plt.savefig(str(out), dpi=160, bbox_inches="tight",
                facecolor=C_BG, edgecolor="none")
    plt.close()
    print(f"Saved: {out}")


# ══════════════════════════════════════════════════════════════════════════════
# DIAGRAM 2 — STATE MATRIX
# Rows = state fields, Columns = nodes in sequence
# Shows which node writes which field and when
# ══════════════════════════════════════════════════════════════════════════════
def make_state():
    NONE_    = 0   # not yet set
    PRESENT_ = 1   # already in state from earlier node
    WRITES_  = 2   # this node writes it NOW

    fields = [
        "intent",
        "slots",
        "allowed",
        "missing_slots",
        "jd_weights",
        "extracted_resumes",
        "scored_resumes",
        "response",
    ]
    field_desc = [
        "classified intent label",
        "extracted parameters",
        "role has permission?",
        "params still needed",
        "JD section weights",
        "resume texts (parsed)",
        "scored + ranked results",
        "final answer to user",
    ]

    node_names  = ["intent_node", "auth_node", "slot_check\nnode",
                   "parallel_weight\n+extract", "scoring_node", "bias_node\n(auto)"]
    node_colors = [C_PIPE, C_PIPE, C_PIPE, C_PAR, C_HR, C_PAR]
    node_short  = ["LLM classifies\nthe message",
                   "Checks role\npermission",
                   "Checks all params\nare present",
                   "Assign weights\n+ parse PDFs",
                   "Score each\nsection, rank",
                   "Fairness audit,\nappend report"]

    # Matrix rows = fields, cols = nodes
    #              intent  auth  slot  parallel  scoring  bias
    matrix = [
        [WRITES_,  PRESENT_, PRESENT_, PRESENT_, PRESENT_, PRESENT_],  # intent
        [WRITES_,  PRESENT_, PRESENT_, PRESENT_, PRESENT_, PRESENT_],  # slots
        [NONE_,    WRITES_,  PRESENT_, PRESENT_, PRESENT_, PRESENT_],  # allowed
        [NONE_,    NONE_,    WRITES_,  PRESENT_, PRESENT_, PRESENT_],  # missing_slots
        [NONE_,    NONE_,    NONE_,    WRITES_,  PRESENT_, PRESENT_],  # jd_weights
        [NONE_,    NONE_,    NONE_,    WRITES_,  PRESENT_, PRESENT_],  # extracted_resumes
        [NONE_,    NONE_,    NONE_,    NONE_,    WRITES_,  PRESENT_],  # scored_resumes
        [NONE_,    NONE_,    NONE_,    NONE_,    WRITES_,  WRITES_],   # response (written, then appended)
    ]

    N_ROWS = len(fields)
    N_COLS = len(node_names)

    # Layout
    FW, FH     = 20, 14
    LABEL_W    = 4.2    # left column width for field names
    HDR_H      = 3.2    # top row height for node headers
    CELL_W     = (FW - LABEL_W) / N_COLS
    CELL_H     = (FH - HDR_H - 1.5) / N_ROWS  # 1.5 bottom margin

    fig, ax = plt.subplots(figsize=(FW * 0.88, FH * 0.88))
    ax.set_xlim(0, FW)
    ax.set_ylim(0, FH)
    ax.axis("off")
    ax.set_facecolor(C_BG)
    fig.patch.set_facecolor(C_BG)

    ax.text(FW / 2, FH - 0.35,
            "AgentState  —  Who Writes What and When  (Scoring Path)",
            ha="center", va="top", fontsize=13, fontweight="bold", color="#1a1a2e")
    ax.text(FW / 2, FH - 0.9,
            "Same state dict travels the full path. Each node reads what it needs, writes only its own fields.",
            ha="center", va="top", fontsize=8.5, color="#555", style="italic")

    TOP_Y = FH - 1.4   # top of matrix area

    # ── Column headers (node names) ─────────────────────────────────────────
    for c, (name, color, short) in enumerate(zip(node_names, node_colors, node_short)):
        cx = LABEL_W + (c + 0.5) * CELL_W
        cy = TOP_Y - HDR_H / 2

        ax.add_patch(FancyBboxPatch(
            (LABEL_W + c * CELL_W + 0.06, TOP_Y - HDR_H + 0.06),
            CELL_W - 0.12, HDR_H - 0.12,
            boxstyle="round,pad=0.1",
            facecolor=color, edgecolor="white", linewidth=1.5,
            alpha=0.90, zorder=3))
        ax.text(cx, cy + 0.5, name, ha="center", va="center",
                fontsize=8.5, color="white", fontweight="bold",
                multialignment="center", zorder=4)
        ax.text(cx, cy - 0.6, short, ha="center", va="center",
                fontsize=7.2, color="white", style="italic",
                multialignment="center", zorder=4)

        # Arrow between columns
        if c < N_COLS - 1:
            ax.annotate("", xy=(LABEL_W + (c + 1) * CELL_W + 0.06, TOP_Y - HDR_H / 2),
                        xytext=(LABEL_W + (c + 1) * CELL_W - 0.06, TOP_Y - HDR_H / 2),
                        arrowprops=dict(arrowstyle="-|>", color="#888", lw=1.2),
                        zorder=5)

    # ── Row labels (field names) ─────────────────────────────────────────────
    for r, (field, desc) in enumerate(zip(fields, field_desc)):
        cy = TOP_Y - HDR_H - (r + 0.5) * CELL_H
        ax.text(LABEL_W - 0.2, cy + 0.18, field,
                ha="right", va="center", fontsize=9,
                color="#111", fontweight="bold")
        ax.text(LABEL_W - 0.2, cy - 0.22, desc,
                ha="right", va="center", fontsize=7.0,
                color="#666", style="italic")

        # Row background alternating
        bg = "#F8F8F8" if r % 2 == 0 else "#FFFFFF"
        ax.add_patch(FancyBboxPatch(
            (LABEL_W, TOP_Y - HDR_H - (r + 1) * CELL_H),
            N_COLS * CELL_W, CELL_H,
            boxstyle="square,pad=0",
            facecolor=bg, edgecolor="none", alpha=0.6, zorder=1))

    # ── Matrix cells ─────────────────────────────────────────────────────────
    for r in range(N_ROWS):
        for c in range(N_COLS):
            status = matrix[r][c]
            color  = node_colors[c]
            cx = LABEL_W + (c + 0.5) * CELL_W
            cy = TOP_Y - HDR_H - (r + 0.5) * CELL_H

            if status == WRITES_:
                # Bright fill — this node writes this field
                ax.add_patch(FancyBboxPatch(
                    (LABEL_W + c * CELL_W + 0.1, TOP_Y - HDR_H - (r + 1) * CELL_H + 0.1),
                    CELL_W - 0.2, CELL_H - 0.2,
                    boxstyle="round,pad=0.08",
                    facecolor=color, edgecolor="white", linewidth=1.2,
                    alpha=0.85, zorder=3))
                ax.text(cx, cy, "WRITES", ha="center", va="center",
                        fontsize=8.5, color="white", fontweight="bold", zorder=4)

            elif status == PRESENT_:
                # Light tint — already in state
                ax.add_patch(FancyBboxPatch(
                    (LABEL_W + c * CELL_W + 0.1, TOP_Y - HDR_H - (r + 1) * CELL_H + 0.1),
                    CELL_W - 0.2, CELL_H - 0.2,
                    boxstyle="round,pad=0.08",
                    facecolor=color, edgecolor="none", linewidth=0,
                    alpha=0.15, zorder=2))
                ax.text(cx, cy, "present", ha="center", va="center",
                        fontsize=7.5, color=color, zorder=3)

            else:
                # NONE — empty / greyed dot
                ax.text(cx, cy, "-", ha="center", va="center",
                        fontsize=12, color="#CCCCCC", zorder=3)

            # Cell border
            ax.add_patch(FancyBboxPatch(
                (LABEL_W + c * CELL_W, TOP_Y - HDR_H - (r + 1) * CELL_H),
                CELL_W, CELL_H,
                boxstyle="square,pad=0",
                facecolor="none", edgecolor="#CCCCCC", linewidth=0.6,
                alpha=1.0, zorder=5))

    # ── END node ─────────────────────────────────────────────────────────────
    end_cx = LABEL_W + (N_COLS - 0.5) * CELL_W + 0.8
    end_cy = TOP_Y - HDR_H - N_ROWS * CELL_H / 2

    ax.add_patch(FancyBboxPatch(
        (end_cx - 1.0, end_cy - 0.45), 2.0, 0.9,
        boxstyle="round,pad=0.1",
        facecolor=C_END, edgecolor="white", linewidth=1.3,
        alpha=0.92, zorder=3))
    ax.text(end_cx, end_cy, "END", ha="center", va="center",
            fontsize=10, color="white", fontweight="bold", zorder=4)
    ax.annotate("", xy=(end_cx - 1.0, end_cy),
                xytext=(LABEL_W + N_COLS * CELL_W, end_cy),
                arrowprops=dict(arrowstyle="-|>", color=C_END, lw=1.5), zorder=5)
    ax.text(end_cx, end_cy - 0.65,
            'state["response"] returned',
            ha="center", fontsize=7.5, color=C_END, style="italic")

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_items = [
        mpatches.Patch(facecolor=C_HR, alpha=0.85, label="WRITES — this node sets this field now"),
        mpatches.Patch(facecolor=C_HR, alpha=0.15, label="present — already set by an earlier node"),
        mpatches.Patch(facecolor="#EEE", edgecolor="#CCC", label="  —  still None (not yet set)"),
    ]
    ax.legend(handles=legend_items, loc="lower left",
              bbox_to_anchor=(0.0, 0.0), fontsize=9,
              framealpha=0.97, title="Cell key", title_fontsize=9.5)

    out = ROOT / "architecture_state_v3.png"
    plt.tight_layout(pad=0.2)
    plt.savefig(str(out), dpi=160, bbox_inches="tight",
                facecolor=C_BG, edgecolor="none")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    make_flow()
    make_state()
