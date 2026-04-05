"""
Chat Page — intent-routed conversational interface via LangGraph.

Author: Hassam Kafeel
"""
from __future__ import annotations

import streamlit as st

from src.db.database import db

# Maximum user turns per session before the chat is locked
_MAX_USER_TURNS = 8


def _count_user_turns(history: list[dict]) -> int:
    return sum(1 for m in history if m["role"] == "user")


def show() -> None:
    user = st.session_state.user
    role = user["role"]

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

    # ── file upload — HR and DBA only ─────────────────────────────────────────
    if role in ("HR", "DBA"):
        with st.expander("📎  Attach Files  (JD or Resumes — PDF / DOCX)", expanded=False):
            uploaded = st.file_uploader(
                "Upload one or more files",
                type=["pdf", "docx", "doc"],
                accept_multiple_files=True,
                key="file_uploader",
                label_visibility="collapsed",
            )

            if uploaded:
                st.session_state.attached_files = [
                    {
                        "name":  f.name,
                        "bytes": f.read(),
                        "type":  f.type or "application/octet-stream",
                    }
                    for f in uploaded
                ]
                st.success(
                    f"{len(uploaded)} file(s) attached: "
                    + ", ".join(f["name"] for f in st.session_state.attached_files)
                )
            else:
                st.session_state.attached_files = []

            if st.session_state.get("attached_files"):
                if st.button("🗑️  Clear attachments", key="clear_files"):
                    st.session_state.attached_files = []
                    st.rerun()

            st.caption(
                "Files are held in memory for this session only and are never "
                "written to disk. They are discarded when you refresh or log out."
            )
    else:
        # non-HR/DBA roles: no file upload needed
        st.session_state.attached_files = []

    st.divider()

    # ── session state init ────────────────────────────────────────────────────
    if "pending_slots" not in st.session_state:
        st.session_state.pending_slots = {}
    if "pending_intent" not in st.session_state:
        st.session_state.pending_intent = None
    if "attached_files" not in st.session_state:
        st.session_state.attached_files = []
    if "chat_loaded" not in st.session_state:
        st.session_state.chat_loaded = False

    # ── load persisted history from DB on first render after login ────────────
    if not st.session_state.chat_loaded:
        db_history = db.get_chat_history(user["id"], limit=100)
        if db_history:
            st.session_state.chat_history = db_history
        else:
            # first-ever session: show greeting
            _HINTS = {
                "DBA":     "add employees, view leave requests, or ask me anything.",
                "HR":      "view or approve leaves, run the resume pipeline, or ask me anything.",
                "Finance": "submit a leave request, check your leave balance, or ask me anything.",
                "IT":      "submit a leave request, check your leave balance, or ask me anything.",
                "Other":   "submit a leave request, check your leave balance, or ask me anything.",
            }
            greeting = (
                f"Hello **{user['full_name'].split()[0]}**! "
                f"I can help you {_HINTS.get(role, 'ask me anything.')}"
            )
            if role in ("HR", "DBA"):
                greeting += " Use the **📎 Attach Files** section above to upload JDs or resumes."
            st.session_state.chat_history = [{"role": "assistant", "content": greeting}]

        st.session_state.chat_loaded = True

    # ── render history ────────────────────────────────────────────────────────
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── turn limit check ──────────────────────────────────────────────────────
    turns_used = _count_user_turns(st.session_state.chat_history)
    turns_left = _MAX_USER_TURNS - turns_used

    if turns_left <= 2 and turns_left > 0:
        st.warning(f"You have {turns_left} message(s) remaining in this session.")

    if turns_left <= 0:
        st.error(
            "You have reached the session limit of 8 messages. "
            "Please log out and log back in to start a new session, "
            "or contact your administrator."
        )
        # offer a reset for DBA only
        if role == "DBA":
            if st.button("🗑️  Clear my chat history", key="clear_chat"):
                db.clear_chat_history(user["id"])
                st.session_state.chat_history = []
                st.session_state.chat_loaded = False
                st.rerun()
        return

    # ── LLM status indicator ──────────────────────────────────────────────────
    llm_ready = st.session_state.get("_llm_ready", None)
    if llm_ready is True:
        st.caption("🟢 LLM ready — llama-3.3-70b-versatile (Groq)")
    elif llm_ready is False:
        st.warning(
            "LLM offline — responses may fail. "
            "Check your GROQ_API_KEY and network connection.",
            icon="🔴",
        )
    # if None: ping hasn't run yet (shouldn't happen after main.py check)

    # ── input ─────────────────────────────────────────────────────────────────
    if prompt := st.chat_input("Type your message..."):
        files = st.session_state.get("attached_files", [])
        display_msg = prompt
        if files:
            file_names = ", ".join(f["name"] for f in files)
            display_msg = f"{prompt}\n\n📎 *Attached: {file_names}*"

        st.session_state.chat_history.append({"role": "user", "content": display_msg})
        db.save_chat_message(user["id"], "user", display_msg)

        with st.chat_message("user"):
            st.markdown(display_msg)

        # lazy import — prevents Ollama connection errors from breaking the sidebar
        from src.graph.main_graph import run_graph

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response, final_state = run_graph(
                    message=prompt,
                    user_id=user["id"],
                    user_name=user["full_name"],
                    user_role=role,
                    slots=st.session_state.pending_slots,
                    history=st.session_state.chat_history[-10:],
                    uploaded_files=files,
                    pending_intent=st.session_state.get("pending_intent"),
                )

        # accumulate slots for multi-turn filling
        # If the user switched intent mid-slot-filling, discard stale slots
        new_intent     = final_state.get("intent")
        pending_intent = st.session_state.get("pending_intent")
        if pending_intent and new_intent and new_intent != pending_intent:
            # User changed topic — reset accumulated slots for previous intent
            st.session_state.pending_slots = {}

        if final_state.get("missing_slots"):
            st.session_state.pending_slots  = final_state.get("slots", {})
            st.session_state.pending_intent = new_intent
        else:
            st.session_state.pending_slots  = {}
            st.session_state.pending_intent = None

        st.session_state.chat_history.append({"role": "assistant", "content": response})
        db.save_chat_message(user["id"], "assistant", response)

        st.rerun()
