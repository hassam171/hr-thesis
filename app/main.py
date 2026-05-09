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
    initial_sidebar_state="expanded",  # Streamlit handles expand/collapse natively
)

from app.style import inject_global_css
from app.pages import login


def _is_valid_user_session(user: object) -> bool:
    """Guard against stale/corrupt session objects that bypass login."""
    if not isinstance(user, dict):
        return False
    required = ("id", "role", "full_name")
    return all(k in user and user[k] is not None for k in required)


# inject global CSS
inject_global_css()

# ── session defaults ──────────────────────────────────────────────────────────
if "user"         not in st.session_state:
    st.session_state.user         = None
if "page"         not in st.session_state:
    st.session_state.page         = "chat"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Normalize stale session data so login screen reliably appears.
if not _is_valid_user_session(st.session_state.get("user")):
    st.session_state.user = None
    if st.session_state.get("page") not in (None, "chat"):
        st.session_state.page = "chat"

# ── LLM health check (once per browser session) ───────────────────────────────
if "_llm_ready" not in st.session_state:
    try:
        from src.llm.groq_client import ping_llm
        st.session_state._llm_ready = ping_llm()
    except Exception:
        st.session_state._llm_ready = False

# ══════════════════════════════════════════════════════════════════════════════
# ROUTING
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.user is None:
    # ── not logged in → show login page (no sidebar) ──────────────────────────
    login.show()

else:
    # ── logged in → sidebar first, then page routing ──────────────────────────
    from app import sidebar
    try:
        sidebar.render()
    except Exception as _sidebar_err:
        st.sidebar.error(f"Sidebar error: {_sidebar_err}")

    # One-shot: expand the sidebar the first time after login in case
    # Streamlit kept it in a collapsed state from the login page.
    if not st.session_state.get("_sidebar_expanded"):
        st.session_state["_sidebar_expanded"] = True
        import streamlit.components.v1 as _c
        _c.html("""
        <script>
          setTimeout(function(){
            try {
              var btn = window.parent.document
                          .querySelector('[data-testid="stExpandSidebarButton"]');
              if (btn) btn.click();
            } catch(e){}
          }, 300);
        </script>
        """, height=0, scrolling=False)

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

    # ── render page (imports are inside show() to prevent startup failures) ───
    if page == "chat":
        from app.pages import chat
        chat.show()

    elif page == "my_leaves":
        from app.pages import my_leaves
        my_leaves.show()

    elif page == "hr_dashboard":
        from app.pages import hr_dashboard
        hr_dashboard.show()

    elif page == "add_employee":
        from app.pages import dba_pages
        dba_pages.show_add_employee()

    elif page == "manage_employees":
        from app.pages import dba_pages
        dba_pages.show_manage_employees()

    elif page == "change_password":
        from app.pages import change_password
        change_password.show()

    else:
        st.error(f"Unknown page: {page}")
