"""
draw_architecture.py
Clean research-paper flowchart.

Shapes:
  Rectangle  — process / agent node
  Hexagon    — decision / router node (auth, slot_check, route_intent)
  Pill       — START / END terminals

Layout:
  Vertical spine (top centre) → horizontal rail → 8 equal columns drop down
  All branch boxes identical size, arrows terminate at box edges exactly.

Run: python scripts/tools/draw_architecture.py
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Polygon
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

C_BG    = "#FFFFFF"
C_PIPE  = "#1A237E"   # navy   — shared pipeline
C_OPS   = "#4E342E"   # brown  — ops agents
C_HR    = "#1B5E20"   # green  — HR agents
C_PAR   = "#004D40"   # teal   — parallel
C_ROUTE = "#4A148C"   # purple — router
C_WARN  = "#B71C1C"   # red    — early exits
C_END   = "#263238"   # slate  — END/START
C_OPS_L = "#EFEBE9"
C_HR_L  = "#E8F5E9"


# ── Shape helpers ──────────────────────────────────────────────────────────────

def rect(ax, cx, cy, w, h, text, fc, tc="white", fs=8.5, bold=False, z=3):
    ax.add_patch(plt.Rectangle(
        (cx - w/2, cy - h/2), w, h,
        facecolor=fc, edgecolor="#FFFFFF", linewidth=1.6, zorder=z))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal",
            multialignment="center", zorder=z+1)


def hexagon(ax, cx, cy, w, h, text, fc, tc="white", fs=8.5, bold=False, z=3):
    """Flat-top hexagon for decision/router nodes."""
    indent = w * 0.18
    pts = np.array([
        [cx - w/2 + indent, cy + h/2],   # top-left
        [cx + w/2 - indent, cy + h/2],   # top-right
        [cx + w/2,          cy],          # mid-right
        [cx + w/2 - indent, cy - h/2],   # bot-right
        [cx - w/2 + indent, cy - h/2],   # bot-left
        [cx - w/2,          cy],          # mid-left
    ])
    ax.add_patch(Polygon(pts, closed=True,
                         facecolor=fc, edgecolor="#FFFFFF", linewidth=1.6, zorder=z))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal",
            multialignment="center", zorder=z+1)
    # return left/right/top/bot edge x,y for arrow attachment
    return {
        "right": (cx + w/2, cy),
        "left":  (cx - w/2, cy),
        "top":   (cx, cy + h/2),
        "bot":   (cx, cy - h/2),
    }


def pill(ax, cx, cy, w, h, text, fc, tc="white", fs=9.0, bold=True, z=3):
    ax.add_patch(FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.15",
        facecolor=fc, edgecolor="#FFFFFF", linewidth=1.5, zorder=z))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal", zorder=z+1)


def arr(ax, x1, y1, x2, y2, color="#333", lw=1.5, dashed=False):
    ls = (0, (4, 3)) if dashed else "solid"
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                linestyle=ls,
                                connectionstyle="arc3,rad=0"),
                zorder=12)


def line_h(ax, y, x1, x2, color="#444", lw=1.5):
    ax.plot([x1, x2], [y, y], color=color, lw=lw, zorder=8,
            solid_capstyle="butt")


def line_v(ax, x, y1, y2, color="#444", lw=1.5):
    ax.plot([x, x], [y1, y2], color=color, lw=lw, zorder=8,
            solid_capstyle="butt")


# ── Layout constants ───────────────────────────────────────────────────────────
FW, FH  = 32, 26
PIPE_X  = 16.0

# Shared pipeline boxes (all same width)
PBW, PBH = 8.5, 0.85    # rect: intent_node
HBW, HBH = 6.5, 1.40    # hexagon: auth, slot_check
RBW, RBH = 8.0, 1.55    # hexagon: route_intent (wider)

# Branch boxes (all identical)
N_BR   = 8
BBW    = 3.55            # branch box width
BHDH   = 0.78            # header strip height inside branch box
BBDH   = 2.10            # body height inside branch box
BBH    = BHDH + BBDH     # total branch box height

# Y levels
Y_TITLE = 25.3
Y_START = 24.2
Y_INT   = 22.8           # intent_node rect top-centre
Y_AUTH  = 21.0           # auth hexagon centre
Y_SLOT  = 19.0           # slot_check hexagon centre
Y_ROUTE = 16.9           # route_intent hexagon centre
BAR_Y   = 14.8           # horizontal distribution rail
BR_CY   = 12.0           # branch box centre-y
END_Y   =  9.3           # END pill centre-y

EW, EH  = 2.4, 0.60      # END pill size

# 8 branch centres — evenly spaced
MARGIN  = 0.4
SLOT_W  = (FW - 2*MARGIN) / N_BR
BR_XS   = [MARGIN + (i + 0.5)*SLOT_W for i in range(N_BR)]


def make():
    fig, ax = plt.subplots(figsize=(24, 18))
    ax.set_xlim(0, FW)
    ax.set_ylim(8.5, FW)
    ax.axis("off")
    ax.set_facecolor(C_BG)
    fig.patch.set_facecolor(C_BG)

    # ── Title ──────────────────────────────────────────────────────────────────
    ax.text(FW/2, Y_TITLE,
            "Multi-Agent HR Recruitment System — Architecture",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#111")
    ax.text(FW/2, Y_TITLE - 0.55,
            "Every message enters the shared pipeline.  "
            "route_intent selects exactly one branch.  "
            "All other agents remain idle.",
            ha="center", va="center", fontsize=9, color="#555", style="italic")

    # ── START ──────────────────────────────────────────────────────────────────
    pill(ax, PIPE_X, Y_START, 3.2, 0.60, "START", C_END)
    arr(ax, PIPE_X, Y_START - 0.30, PIPE_X, Y_INT + PBH/2)

    # ── intent_node (rectangle) ────────────────────────────────────────────────
    rect(ax, PIPE_X, Y_INT, PBW, PBH,
         "intent_node   —   LLM classifies intent  +  extracts parameter slots",
         C_PIPE, fs=9.5)
    arr(ax, PIPE_X, Y_INT - PBH/2, PIPE_X, Y_AUTH + HBH/2)

    # ── auth_node (hexagon — decision) ─────────────────────────────────────────
    edges_auth = hexagon(ax, PIPE_X, Y_AUTH, HBW, HBH,
                         "auth_node\nRole permitted?",
                         C_PIPE, fs=9)
    # NO  → right
    arr(ax, edges_auth["right"][0], edges_auth["right"][1],
        PIPE_X + 9.0, Y_AUTH, color=C_WARN)
    pill(ax, PIPE_X + 11.0, Y_AUTH, 3.8, 0.62, "BLOCKED  →  END", C_WARN, fs=8.5)
    ax.text(PIPE_X + 7.0, Y_AUTH + 0.22, "NO", fontsize=8.5,
            color=C_WARN, fontweight="bold")
    # YES → down
    ax.text(PIPE_X + 0.28, Y_AUTH - 0.78, "YES", fontsize=8.5,
            color="#333", fontweight="bold")
    arr(ax, edges_auth["bot"][0], edges_auth["bot"][1],
        PIPE_X, Y_SLOT + HBH/2)

    # ── slot_check_node (hexagon — decision) ───────────────────────────────────
    edges_slot = hexagon(ax, PIPE_X, Y_SLOT, HBW, HBH,
                         "slot_check_node\nAll params present?",
                         C_PIPE, fs=9)
    # NO → right
    arr(ax, edges_slot["right"][0], edges_slot["right"][1],
        PIPE_X + 9.0, Y_SLOT, color=C_WARN)
    pill(ax, PIPE_X + 11.0, Y_SLOT, 3.8, 0.62, "Follow-up → next turn", C_WARN, fs=8.5)
    ax.text(PIPE_X + 7.0, Y_SLOT + 0.22, "NO", fontsize=8.5,
            color=C_WARN, fontweight="bold")
    # Multi-turn dashed loop back to START
    ax.annotate("", xy=(PIPE_X + PBW/2 + 0.1, Y_START),
                xytext=(PIPE_X + 12.9, Y_SLOT + 0.3),
                arrowprops=dict(arrowstyle="-|>", color=C_WARN, lw=1.1,
                                linestyle=(0,(4,3)),
                                connectionstyle="arc3,rad=-0.20"),
                zorder=12)
    ax.text(PIPE_X + 15.2, 20.7, "multi-turn\nslot loop",
            fontsize=8, color=C_WARN, ha="center", style="italic")
    # YES → down
    ax.text(PIPE_X + 0.28, Y_SLOT - 0.78, "YES", fontsize=8.5,
            color="#333", fontweight="bold")
    arr(ax, edges_slot["bot"][0], edges_slot["bot"][1],
        PIPE_X, Y_ROUTE + RBH/2)

    # ── route_intent (hexagon — router) ────────────────────────────────────────
    edges_route = hexagon(ax, PIPE_X, Y_ROUTE, RBW, RBH,
                          "route_intent\nSelect ONE branch",
                          C_ROUTE, fs=10.5, bold=True)

    # ── Distribution rail and vertical drops ───────────────────────────────────
    line_v(ax, PIPE_X, edges_route["bot"][1], BAR_Y, color="#555")
    line_h(ax, BAR_Y, BR_XS[0], BR_XS[-1], color="#555")
    for bx in BR_XS:
        # vertical line from rail to top of branch box — EXACT edge
        arr(ax, bx, BAR_Y, bx, BR_CY + BBH/2, color="#555", lw=1.4)

    # ── Group backgrounds ──────────────────────────────────────────────────────
    # Ops group (branches 0–3)
    gpad = 0.18
    ax.add_patch(plt.Rectangle(
        (BR_XS[0] - BBW/2 - gpad, END_Y - EH/2 - 0.25),
        BR_XS[3] + BBW/2 + gpad - (BR_XS[0] - BBW/2 - gpad),
        (BR_CY + BBH/2 + 0.5) - (END_Y - EH/2 - 0.25),
        facecolor=C_OPS_L, edgecolor=C_OPS, linewidth=1.3,
        alpha=0.5, zorder=1))
    ax.text((BR_XS[0] + BR_XS[3])/2, BAR_Y + 0.50,
            "Ops Agents",
            ha="center", fontsize=10.5, color=C_OPS, fontweight="bold", zorder=2)

    # HR group (branches 4–7)
    ax.add_patch(plt.Rectangle(
        (BR_XS[4] - BBW/2 - gpad, END_Y - EH/2 - 0.25),
        BR_XS[7] + BBW/2 + gpad - (BR_XS[4] - BBW/2 - gpad),
        (BR_CY + BBH/2 + 0.5) - (END_Y - EH/2 - 0.25),
        facecolor=C_HR_L, edgecolor=C_HR, linewidth=1.3,
        alpha=0.5, zorder=1))
    ax.text((BR_XS[4] + BR_XS[7])/2, BAR_Y + 0.50,
            "Resume Pipeline  (main contribution)",
            ha="center", fontsize=10.5, color=C_HR, fontweight="bold", zorder=2)

    # ── 8 Branch nodes ─────────────────────────────────────────────────────────
    branches = [
        (C_OPS, "leave_node",
         "LeaveAgent\n8 tools\nLEAVE_* intents"),
        (C_OPS, "finance_node",
         "FinanceAgent\n7 tools\nFINANCE_* intents"),
        (C_OPS, "project_node",
         "ProjectAgent\n7 tools + ChromaDB\nPROJECT_* intents"),
        (C_OPS, "general_node",
         "Direct LLM  (no tools)\nGENERAL / UNKNOWN"),
        (C_HR,  "resume_node",
         "ExtractorAgent\n7 tools\nHR_EXTRACT_RESUME"),
        (C_PAR, "scoring fanout\n[PARALLEL]",
         "weight_node +\nextract_node →\nscoring_node\nHR_SCORE_*"),
        (C_HR,  "bias_node",
         "BiasAgent\n7 tools\nHR_BIAS_CHECK"),
        (C_HR,  "explain_node",
         "ExplainAgent\n5 tools\nHR_EXPLAIN_SCORE"),
    ]

    for bx, (fc, hdr, body) in zip(BR_XS, branches):
        top_y  = BR_CY + BBH/2
        mid_y  = BR_CY + BBH/2 - BHDH
        bot_y  = BR_CY - BBH/2

        # Header strip (solid colour)
        ax.add_patch(plt.Rectangle(
            (bx - BBW/2, mid_y), BBW, BHDH,
            facecolor=fc, edgecolor="#FFFFFF", linewidth=1.3, zorder=3))
        ax.text(bx, mid_y + BHDH/2, hdr,
                ha="center", va="center", fontsize=7.5,
                color="white", fontweight="bold",
                multialignment="center", zorder=4)

        # Body (very light tint)
        ax.add_patch(plt.Rectangle(
            (bx - BBW/2, bot_y), BBW, BBDH,
            facecolor=fc, edgecolor="#FFFFFF", linewidth=1.3,
            alpha=0.14, zorder=3))
        ax.text(bx, bot_y + BBDH/2, body,
                ha="center", va="center", fontsize=7.5,
                color="#111", multialignment="center", zorder=4)

        # Outer border
        ax.add_patch(plt.Rectangle(
            (bx - BBW/2, bot_y), BBW, BBH,
            facecolor="none", edgecolor=fc, linewidth=1.6, zorder=5))

        # Arrow from bottom of box to top of END — exact edges
        arr(ax, bx, bot_y, bx, END_Y + EH/2, color=C_END, lw=1.4)

        # END pill
        pill(ax, bx, END_Y, EW, EH, "END", C_END, fs=8.5)

    # Auto-chain dashed arrow: scoring → bias
    scx, bix = BR_XS[5], BR_XS[6]
    arr(ax, scx + BBW/2, BR_CY - 0.4,
        bix - BBW/2, BR_CY - 0.4,
        color=C_PAR, lw=1.3, dashed=True)
    ax.text((scx + bix)/2, BR_CY - 0.88,
            "auto-chain  (batch ≥ 2)",
            ha="center", fontsize=7.2, color=C_PAR, style="italic")

    # ── Extensibility note ────────────────────────────────────────────────────
    ax.text(FW/2, 8.9,
            "Extensibility:  new domain  =  1 intent label  +  1 node."
            "   Shared pipeline requires no changes.",
            ha="center", fontsize=9, color="#333", style="italic",
            bbox=dict(boxstyle="square,pad=0.4", facecolor="#F3E5F5",
                      edgecolor=C_ROUTE, linewidth=1.0, alpha=0.95))

    # ── Shape legend ──────────────────────────────────────────────────────────
    # Mini shapes in legend
    legend_items = [
        mpatches.Patch(color=C_PIPE,  label="Process node  (rectangle)"),
        mpatches.Patch(color=C_ROUTE, label="Decision / router  (hexagon)"),
        mpatches.Patch(color=C_OPS,   label="Ops agents  (leave / finance / project / general)"),
        mpatches.Patch(color=C_HR,    label="HR resume agents  (extract / bias / explain)"),
        mpatches.Patch(color=C_PAR,   label="Parallel scoring branch  +  auto-bias chain"),
        mpatches.Patch(color=C_WARN,  label="Early exits  —  blocked  /  follow-up"),
        mpatches.Patch(color=C_END,   label="START / END  (pill / terminal)"),
    ]
    ax.legend(handles=legend_items, loc="lower left",
              bbox_to_anchor=(0.0, 0.0), fontsize=8.5,
              framealpha=0.97, title="Shape key", title_fontsize=9,
              edgecolor="#BBBBBB")

    out = ROOT / "architecture.png"
    plt.tight_layout(pad=0.1)
    plt.savefig(str(out), dpi=160, bbox_inches="tight",
                facecolor=C_BG, edgecolor="none")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    make()
