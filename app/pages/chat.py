"""
Chat Page — intent-routed conversational interface via LangGraph.

Author: Hassam Kafeel
"""
from __future__ import annotations

import streamlit as st

from src.db.database import db
from src.graph.main_graph import run_graph


def show() -> None:
    user = st.session_state.user

    st.markdown('<div class="page-title">💬 Chat</div>', unsafe_allow_html=True)

    # ── unread notifications banner ───────────────────────────────────────────
    unread = db.get_unread_notifications(user["id"])
    if unread:
        with st.expander(f"🔔  {len(unread)} new notification(s)", expanded=True):
            for n in unread:
                st.markdown(
                    f"• {n['message']}  "
                    f"<small style='opacity:0.5'>{n['created_at'][5:16]}</small>",
                    unsafe_allow_html=True,
                )
            if st.button("Mark all as read", key="mark_read"):
                db.mark_all_notifications_read(user["id"])
                st.rerun()

    st.divider()

    # ── session state init ────────────────────────────────────────────────────
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "pending_slots" not in st.session_state:
        st.session_state.pending_slots = {}   # accumulated across turns

    # greeting on first load
    if not st.session_state.chat_history:
        _HINTS = {
            "DBA":     "add employees, view leave requests, or ask me anything.",
            "HR":      "view or approve leaves, run the resume pipeline, or ask me anything.",
            "Finance": "submit a leave request, check your leave status, or ask me anything.",
            "IT":      "submit a leave request, check your leave status, or ask me anything.",
            "Other":   "submit a leave request, check your leave status, or ask me anything.",
        }
        greeting = (
            f"Hello **{user['full_name'].split()[0]}**! "
            f"I can help you {_HINTS.get(user['role'], 'ask me anything.')}"
        )
        st.session_state.chat_history.append(
            {"role": "assistant", "content": greeting}
        )

    # ── render history ────────────────────────────────────────────────────────
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── input ─────────────────────────────────────────────────────────────────
    if prompt := st.chat_input("Type your message..."):
        # add user message to history
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # run through LangGraph
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response, final_state = run_graph(
                    message=prompt,
                    user_id=user["id"],
                    user_name=user["full_name"],
                    user_role=user["role"],
                    slots=st.session_state.pending_slots,
                    history=st.session_state.chat_history[-10:],
                )

            # accumulate slots for multi-turn filling
            if final_state.get("missing_slots"):
                # merge new slots into pending, keep waiting
                st.session_state.pending_slots = final_state.get("slots", {})
            else:
                # intent completed — clear pending slots
                st.session_state.pending_slots = {}

            st.markdown(response)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": response}
        )

        # refresh sidebar notification count
        st.rerun()
