"""
Login Page — Bahria University Islamabad AI Center
Full-screen branded login with BU building background.

Author: Hassam Kafeel
"""
import streamlit as st

from app.style import login_page_css, logo_html, ASSETS_DIR
from src.db.database import db


def show() -> None:
    login_page_css()
    # keep sidebar initialised (empty) so Streamlit never marks it as "absent"
    st.sidebar.empty()

    # ── centre column ─────────────────────────────────────────────────────────
    _, col, _ = st.columns([1, 1.2, 1])

    with col:
        st.write("")
        st.write("")

        # ── logo ──────────────────────────────────────────────────────────────
        import base64
        logo_path = ASSETS_DIR / "bahria-university-logo.png"
        if logo_path.exists():
            b64 = base64.b64encode(logo_path.read_bytes()).decode()
            st.html(
                f'<div style="text-align:center;margin-bottom:4px;">'
                f'<img src="data:image/png;base64,{b64}" '
                f'width="100" style="border-radius:50%;display:inline-block;"/>'
                f'</div>'
            )
        else:
            st.html(
                '<div style="text-align:center;margin-bottom:8px;">'
                '<div style="width:90px;height:90px;border-radius:50%;'
                'background:#C9A84C;display:flex;align-items:center;'
                'justify-content:center;margin:auto;">'
                '<span style="color:#1B2A6B;font-weight:900;font-size:28px;">BU</span>'
                '</div></div>'
            )

        # ── title block ───────────────────────────────────────────────────────
        st.html("""
        <div style="text-align:center; margin-bottom: 20px;">
            <div style="color:#B8860B; font-size:0.85rem; font-weight:700;
                        letter-spacing:2.5px; text-transform:uppercase;">
                Bahria University Islamabad
            </div>
            <div style="color:#1B2A6B; font-size:1.6rem; font-weight:800;
                        margin-top:4px; line-height:1.2;">
                AI Center
            </div>
            <div style="color:#4B5563; font-size:0.85rem;
                        margin-top:6px; letter-spacing:0.5px;">
                HR Management System
            </div>
            <hr style="border:none; border-top:1px solid #CBD5E1;
                       margin:18px 0 4px 0;">
        </div>
        """)

        # ── login form ────────────────────────────────────────────────────────
        with st.form("login_form", clear_on_submit=False):
            pin      = st.text_input("Employee PIN / CNIC",
                                     placeholder="e.g. 01-249232-009")
            password = st.text_input("Password",
                                     type="password",
                                     placeholder="Enter your password")
            st.write("")
            submitted = st.form_submit_button(
                "Login",
                use_container_width=True,
                type="primary",
            )

        # ── handle submit ─────────────────────────────────────────────────────
        if submitted:
            if not pin or not password:
                st.error("Please enter both PIN and password.")
            else:
                user = db.verify_login(pin.strip(), password)
                if user:
                    st.session_state.user         = user
                    st.session_state.page         = "chat"
                    st.session_state.chat_history = []
                    st.session_state.agent_state  = {}
                    st.session_state.chat_loaded  = False
                    st.rerun()
                else:
                    st.error("Invalid PIN or password. Please try again.")

        # ── footer ────────────────────────────────────────────────────────────
        st.html("""
        <div style="text-align:center; color:#94A3B8;
                    font-size:0.72rem; margin-top:28px;">
            Bahria University Islamabad &nbsp;·&nbsp; MS Data Science Thesis
        </div>
        """)
