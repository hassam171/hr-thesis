"""
My Leaves Page — employee view of own leave history.

Author: Hassam Kafeel
"""
from __future__ import annotations

import streamlit as st

from app.style import status_pill
from src.db.database import db


def show() -> None:
    user = st.session_state.user
    st.markdown('<div class="page-title">📅 My Leaves</div>',
                unsafe_allow_html=True)

    leaves = db.get_leaves_by_employee(user["id"])

    if not leaves:
        st.info("You have not submitted any leave requests yet.")
        st.caption("Use the Chat to submit a leave request.")
        return

    # ── quick stats ───────────────────────────────────────────────────────────
    total    = len(leaves)
    pending  = sum(1 for l in leaves if l["status"] == "PENDING")
    approved = sum(1 for l in leaves if l["status"] == "APPROVED")
    rejected = sum(1 for l in leaves if l["status"] == "REJECTED")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total",    total)
    m2.metric("Pending",  pending)
    m3.metric("Approved", approved)
    m4.metric("Rejected", rejected)
    st.divider()

    # ── filter ────────────────────────────────────────────────────────────────
    status_f = st.selectbox("Filter by status",
                             ["All", "PENDING", "APPROVED", "REJECTED"])
    filtered = leaves if status_f == "All" else [
        l for l in leaves if l["status"] == status_f
    ]

    # ── leave cards ───────────────────────────────────────────────────────────
    for leave in filtered:
        pill = status_pill(leave["status"])
        with st.expander(
            f"{leave['leave_type']}  |  "
            f"{leave['from_date']} → {leave['to_date']}  |  "
            f"{leave['status']}",
            expanded=(leave["status"] == "PENDING"),
        ):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Type:** {leave['leave_type']}")
                st.markdown(f"**From:** {leave['from_date']}")
                st.markdown(f"**To:** {leave['to_date']}")
                st.markdown(f"**Reason:** {leave.get('reason') or '—'}")
            with c2:
                st.markdown(f"**Status:** ", unsafe_allow_html=False)
                st.markdown(pill, unsafe_allow_html=True)
                st.markdown(f"**Submitted:** {leave['submitted_at'][:16]}")
                if leave.get("reviewer_name"):
                    st.markdown(f"**Reviewed by:** {leave['reviewer_name']}")
                    st.markdown(f"**Reviewed on:** {leave['reviewed_at'][:10]}")
                if leave.get("hr_comments"):
                    st.info(f"HR Comment: {leave['hr_comments']}")
