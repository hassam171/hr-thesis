"""
HR Dashboard — view pending leave requests, approve / reject.

Author: Hassam Kafeel
"""
from __future__ import annotations

import streamlit as st

from app.style import status_pill
from src.db.database import db


def show() -> None:
    st.markdown('<div class="page-title">✅ Leave Requests</div>',
                unsafe_allow_html=True)

    tab_pending, tab_all = st.tabs(["🕐 Pending", "📋 All Requests"])

    # ══════════════════════════════════════════════════════════════════════════
    # PENDING TAB
    # ══════════════════════════════════════════════════════════════════════════
    with tab_pending:
        pending = db.get_pending_leaves()

        if not pending:
            st.success("No pending leave requests.")
        else:
            st.markdown(f"**{len(pending)}** request(s) awaiting decision")
            st.divider()

            for leave in pending:
                _render_leave_card(leave, show_actions=True)

    # ══════════════════════════════════════════════════════════════════════════
    # ALL REQUESTS TAB
    # ══════════════════════════════════════════════════════════════════════════
    with tab_all:
        all_leaves = db.get_all_leaves()

        if not all_leaves:
            st.info("No leave requests found.")
            return

        # quick stats
        total    = len(all_leaves)
        pending  = sum(1 for l in all_leaves if l["status"] == "PENDING")
        approved = sum(1 for l in all_leaves if l["status"] == "APPROVED")
        rejected = sum(1 for l in all_leaves if l["status"] == "REJECTED")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total",    total)
        m2.metric("Pending",  pending)
        m3.metric("Approved", approved)
        m4.metric("Rejected", rejected)
        st.divider()

        # filter
        col1, col2 = st.columns([2, 1])
        with col1:
            search = st.text_input("Search by employee name", key="all_search")
        with col2:
            status_f = st.selectbox("Filter by status",
                                    ["All", "PENDING", "APPROVED", "REJECTED"],
                                    key="all_status")

        filtered = all_leaves
        if search:
            filtered = [l for l in filtered
                        if search.lower() in l.get("employee_name", "").lower()]
        if status_f != "All":
            filtered = [l for l in filtered if l["status"] == status_f]

        for leave in filtered:
            _render_leave_card(leave, show_actions=(leave["status"] == "PENDING"))


# ── leave card ────────────────────────────────────────────────────────────────

def _render_leave_card(leave: dict, show_actions: bool = False) -> None:
    emp_name = leave.get("employee_name", f"Employee #{leave['employee_id']}")
    dept     = leave.get("employee_department", "")
    desig    = leave.get("employee_designation", "")

    header = (
        f"{emp_name}  —  **{leave['leave_type']}**  "
        f"|  {leave['from_date']} → {leave['to_date']}"
    )

    with st.expander(header, expanded=show_actions):
        c1, c2 = st.columns([3, 2])

        with c1:
            st.markdown(f"**Employee:** {emp_name}")
            st.markdown(f"**Department:** {dept}  ·  {desig}")
            st.markdown(f"**Leave type:** {leave['leave_type']}")
            st.markdown(f"**Duration:** {leave['from_date']}  →  {leave['to_date']}")
            st.markdown(f"**Reason:** {leave.get('reason') or '—'}")
            st.markdown(f"**Submitted:** {leave['submitted_at'][:16]}")

            pill_html = status_pill(leave["status"])
            if leave.get("reviewer_name"):
                pill_html += (
                    f"&nbsp; reviewed by <b>{leave['reviewer_name']}</b>"
                    f" on {leave['reviewed_at'][:10]}"
                )
            st.markdown(pill_html, unsafe_allow_html=True)

            if leave.get("hr_comments"):
                st.info(f"Comment: {leave['hr_comments']}")

        with c2:
            if show_actions:
                st.markdown("**Decision**")
                comment = st.text_area("Comment (optional)",
                                       key=f"comment_{leave['id']}",
                                       placeholder="Reason for rejection, etc.",
                                       height=80)

                col_a, col_r = st.columns(2)
                with col_a:
                    if st.button("Approve", key=f"approve_{leave['id']}",
                                 type="primary", use_container_width=True):
                        db.approve_leave(
                            leave["id"],
                            st.session_state.user["id"],
                            comment,
                        )
                        st.success("Approved.")
                        st.rerun()
                with col_r:
                    if st.button("Reject", key=f"reject_{leave['id']}",
                                 type="secondary", use_container_width=True):
                        if not comment.strip():
                            st.error("Please provide a reason for rejection.")
                        else:
                            db.reject_leave(
                                leave["id"],
                                st.session_state.user["id"],
                                comment,
                            )
                            st.warning("Rejected.")
                            st.rerun()

        st.markdown("---")
