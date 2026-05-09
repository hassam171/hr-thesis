"""
Login Page — Bahria University Islamabad AI Center
Full-screen branded login with BU building background.

Author: Hassam Kafeel
"""
import streamlit as st

from app.style import login_page_css, logo_html, ASSETS_DIR
from src.db.database import db


def _render_html(html: str) -> None:
    """Render HTML with broad Streamlit version compatibility."""
    if hasattr(st, "html"):
        st.html(html)
    else:
        st.markdown(html, unsafe_allow_html=True)


def show() -> None:
    # Keep this simple and stable (no fragile HTML overlay while app is in testing).
    st.sidebar.empty()
    st.title("HR Management System Login")
    st.caption("Bahria University Islamabad - AI Center")

    pin = st.text_input("Employee PIN / CNIC", placeholder="e.g. 01-249232-009", key="login_pin")
    password = st.text_input("Password", type="password", placeholder="Enter your password", key="login_password")
    submitted = st.button("Login", use_container_width=True, type="primary", key="login_submit")

    if submitted:
        if not pin or not password:
            st.error("Please enter both PIN and password.")
        else:
            user = db.verify_login(pin.strip(), password)
            if user:
                st.session_state.user = user
                st.session_state.page = "chat"
                st.session_state.chat_history = []
                st.session_state.agent_state = {}
                st.session_state.chat_loaded = False
                st.rerun()
            else:
                st.error("Invalid PIN or password. Please try again.")
