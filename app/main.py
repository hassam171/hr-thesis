"""
Bahria University AI Center — HR Management System
Main Streamlit entry point.

Run with:
    streamlit run app/main.py

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
University: Bahria University Islamabad
"""

import sys
from pathlib import Path

# ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

# ── page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="BUAIC — HR System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

from app.style import inject_global_css
from app.pages import login

# inject global CSS
inject_global_css()

# ── session defaults ──────────────────────────────────────────────────────────
if "user"         not in st.session_state:
    st.session_state.user         = None
if "page"         not in st.session_state:
    st.session_state.page         = "chat"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ══════════════════════════════════════════════════════════════════════════════
# ROUTING
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.user is None:
    # ── not logged in → show login page (no sidebar) ──────────────────────────
    login.show()

else:
    # ── logged in → sidebar + page routing ───────────────────────────────────
    from app import sidebar
    from app.pages import (
        chat,
        my_leaves,
        hr_dashboard,
        dba_pages,
        change_password,
    )

    sidebar.render()

    page = st.session_state.get("page", "chat")
    user = st.session_state.user
    role = user["role"]

    # ── access control ────────────────────────────────────────────────────────
    HR_ONLY  = {"hr_dashboard"}
    DBA_ONLY = {"add_employee", "manage_employees"}

    if page in HR_ONLY and role not in ("HR", "DBA"):
        st.error("Access denied.")
        st.stop()

    if page in DBA_ONLY and role != "DBA":
        st.error("Access denied.")
        st.stop()

    # ── render page ───────────────────────────────────────────────────────────
    if page == "chat":
        chat.show()

    elif page == "my_leaves":
        my_leaves.show()

    elif page == "hr_dashboard":
        hr_dashboard.show()

    elif page == "add_employee":
        dba_pages.show_add_employee()

    elif page == "manage_employees":
        dba_pages.show_manage_employees()

    elif page == "change_password":
        change_password.show()

    else:
        st.error(f"Unknown page: {page}")
