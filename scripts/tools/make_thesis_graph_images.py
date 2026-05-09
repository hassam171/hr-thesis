from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "diagrams"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, text, fc="#EEF3FF", ec="#2F3E75", lw=1.5, dashed=False, fs=10):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        linestyle="--" if dashed else "-",
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
    return (x, y, w, h)


def right_mid(b):
    x, y, w, h = b
    return (x + w, y + h / 2)


def left_mid(b):
    x, y, w, h = b
    return (x, y + h / 2)


def top_mid(b):
    x, y, w, h = b
    return (x + w / 2, y + h)


def bottom_mid(b):
    x, y, w, h = b
    return (x + w / 2, y)


def arrow(ax, p1, p2, dashed=False):
    a = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="->",
        mutation_scale=12,
        linewidth=1.4,
        linestyle="--" if dashed else "-",
        color="#1F2937",
    )
    ax.add_patch(a)


def draw_simple_overview():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(
        9,
        9.25,
        "Multi-Agent HR System (LangGraph Overview)",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
    )

    b_user = box(ax, 1.2, 4.6, 2.0, 1.1, "User Query", fc="#F9FAFB")
    b_intent = box(ax, 3.8, 4.6, 2.1, 1.1, "Intent\nClassification")
    b_auth = box(ax, 6.5, 4.6, 2.0, 1.1, "Authorization\n(Role-based)", fc="#FFF7ED", ec="#9A3412")
    b_slot = box(ax, 9.1, 4.6, 1.9, 1.1, "Slot Check")
    b_route = box(ax, 11.6, 4.6, 2.3, 1.1, "Route by Intent", fc="#ECFEFF", ec="#155E75")

    arrow(ax, right_mid(b_user), left_mid(b_intent))
    arrow(ax, right_mid(b_intent), left_mid(b_auth))
    arrow(ax, right_mid(b_auth), left_mid(b_slot))
    arrow(ax, right_mid(b_slot), left_mid(b_route))

    ax.text(
        8.6,
        4.0,
        "HR: recruitment + HR operations\nOthers: leave/project/general only",
        ha="center",
        va="top",
        fontsize=9.5,
        color="#7C2D12",
    )

    b_hr = box(
        ax,
        14.7,
        7.0,
        2.9,
        2.1,
        "HR Pipeline\n- Resume Extraction\n- Weight Assignment\n- Scoring\n- Bias Audit (batch)",
        fc="#ECFDF3",
        ec="#166534",
        fs=9.5,
    )
    b_leave = box(ax, 14.7, 5.5, 2.9, 1.0, "Leave Agent", fc="#FEF3C7", ec="#92400E")
    b_project = box(ax, 14.7, 4.0, 2.9, 1.0, "Project Agent", fc="#EDE9FE", ec="#5B21B6")
    b_general = box(ax, 14.7, 2.5, 2.9, 1.0, "General Agent", fc="#F3F4F6", ec="#374151")
    for target in [b_hr, b_leave, b_project, b_general]:
        arrow(ax, right_mid(b_route), left_mid(target))

    ax.text(
        1.2,
        0.35,
        "Legend: solid arrow = active flow",
        ha="left",
        va="bottom",
        fontsize=9,
        color="#374151",
    )

    out = OUT_DIR / "thesis_langgraph_simple.png"
    fig.subplots_adjust(left=0.04, right=0.96, top=0.93, bottom=0.08)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def draw_scoring_detail():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(
        10,
        9.25,
        "HR Scoring Pipeline (Detailed LangGraph Branch)",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
    )

    b_intent = box(ax, 1.4, 4.4, 2.8, 1.2, "Scoring Intent\n(HR only)", fc="#FFF7ED", ec="#9A3412")
    b_gate = box(ax, 4.8, 4.4, 2.5, 1.2, "Auth + Slot\nChecks", fc="#DBEAFE", ec="#1D4ED8")
    b_fan = box(ax, 7.9, 4.4, 2.5, 1.2, "scoring_fanout", fc="#E0F2FE", ec="#0369A1")

    b_w = box(ax, 11.1, 6.4, 3.6, 1.2, "parallel_weight\n(JD -> weights)", fc="#ECFDF3", ec="#166534")
    b_e = box(ax, 11.1, 2.4, 3.6, 1.2, "parallel_extract\n(resume -> sections)", fc="#ECFDF3", ec="#166534")
    b_s = box(ax, 15.3, 4.4, 2.8, 1.2, "scoring_node\nResumeScoringAgent", fc="#FEF3C7", ec="#92400E", fs=9.5)
    b_exp = box(ax, 15.3, 2.4, 2.8, 1.2, "explainability\n(explain_node)", fc="#F5F3FF", ec="#6D28D9", fs=9.3)
    b_bias = box(ax, 11.1, 0.8, 3.6, 1.2, "bias_node\n(auto if batch >= 2)", fc="#FCE7F3", ec="#9D174D", dashed=True, fs=9.3)

    b_end = box(ax, 18.5, 4.4, 1.2, 1.2, "END", fc="#F3F4F6", ec="#374151")

    arrow(ax, right_mid(b_intent), left_mid(b_gate))
    arrow(ax, right_mid(b_gate), left_mid(b_fan))
    arrow(ax, right_mid(b_fan), left_mid(b_w))
    arrow(ax, right_mid(b_fan), left_mid(b_e))
    arrow(ax, right_mid(b_w), top_mid(b_s))
    arrow(ax, right_mid(b_e), bottom_mid(b_s))
    arrow(ax, bottom_mid(b_s), top_mid(b_exp))
    arrow(ax, right_mid(b_s), left_mid(b_end))
    arrow(ax, right_mid(b_exp), (18.5, 4.9))
    arrow(ax, bottom_mid(b_s), top_mid(b_bias), dashed=True)
    arrow(ax, right_mid(b_bias), (18.5, 4.6), dashed=True)

    ax.text(1.0, 0.35, "Caption note: parallel_weight and parallel_extract both feed scoring_node directly; explainability and bias flow to END.", fontsize=9, color="#374151")

    out = OUT_DIR / "thesis_scoring_detailed.png"
    fig.subplots_adjust(left=0.04, right=0.96, top=0.93, bottom=0.08)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = draw_simple_overview()
    p2 = draw_scoring_detail()
    print(f"Saved: {p1}")
    print(f"Saved: {p2}")
