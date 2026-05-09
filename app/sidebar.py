"""
Sidebar — role-based navigation + notification bell + logout.

Author: Hassam Kafeel
"""
from __future__ import annotations

import streamlit as st

from app.style import ASSETS_DIR, BU_GOLD
from src.db.database import db


def _render_html(html: str) -> None:
    """Render HTML with broad Streamlit version compatibility."""
    if hasattr(st, "html"):
        st.html(html)
    else:
        st.markdown(html, unsafe_allow_html=True)


_PAGES_ALL = [
    ("chat",            "💬  Chat"),
    ("my_leaves",       "📅  My Leaves"),
    ("change_password", "🔑  Change Password"),
]
_PAGES_HR = [
    ("chat",            "💬  Chat"),
    ("hr_dashboard",    "✅  Leave Requests"),
    ("my_leaves",       "📅  My Leaves"),
    ("change_password", "🔑  Change Password"),
]
_PAGES_DBA = [
    ("chat",             "💬  Chat"),
    ("add_employee",     "➕  Add Employee"),
    ("manage_employees", "👥  Manage Employees"),
    ("hr_dashboard",     "✅  Leave Requests"),
    ("my_leaves",        "📅  My Leaves"),
    ("change_password",  "🔑  Change Password"),
]
_ROLE_PAGES: dict[str, list] = {
    "DBA":     _PAGES_DBA,
    "HR":      _PAGES_HR,
    "Finance": _PAGES_ALL,
    "IT":      _PAGES_ALL,
    "Other":   _PAGES_ALL,
}

_ROLE_COLORS = {
    "DBA":     "#C9A84C",
    "HR":      "#a78bfa",
    "Finance": "#6ee7b7",
    "IT":      "#7dd3fc",
    "Other":   "#d1d5db",
}


def render() -> None:
    user = st.session_state.get("user")
    if not user:
        return

    with st.sidebar:
        # ── logo + brand ──────────────────────────────────────────────────────
        logo_path = ASSETS_DIR / "bahria-university-logo.png"
        if logo_path.exists():
            c1, c2, c3 = st.columns([1, 2, 1])
            with c2:
                st.image(str(logo_path), width=70)
        else:
            _render_html(
                '<div style="text-align:center;padding:8px 0;">'
                '<div style="width:60px;height:60px;border-radius:50%;'
                'background:#C9A84C;display:flex;align-items:center;'
                'justify-content:center;margin:auto;">'
                '<span style="color:#1B2A6B;font-weight:900;font-size:20px;">BU</span>'
                '</div></div>'
            )

        _render_html(
            '<div style="text-align:center;color:#C9A84C;font-size:0.7rem;'
            'font-weight:700;letter-spacing:1.5px;text-transform:uppercase;'
            'margin-bottom:4px;">Bahria University<br>AI Center</div>'
        )
        st.divider()

        # ── user info ─────────────────────────────────────────────────────────
        unread     = db.unread_count(user["id"])
        role_color = _ROLE_COLORS.get(user["role"], "#d1d5db")
        bell       = f"🔔 {unread} new" if unread > 0 else ""

        _render_html(f"""
        <div style="padding:6px 0 10px 0;">
            <div style="font-weight:700;font-size:0.95rem;color:white;">
                {user['full_name']}
            </div>
            <div style="font-size:0.75rem;color:rgba(255,255,255,0.6);margin:2px 0;">
                {user['designation']} · {user['department']}
            </div>
            <div style="margin-top:6px;display:flex;align-items:center;gap:8px;">
                <span style="background:{role_color};color:#1B2A6B;font-size:11px;
                             font-weight:700;padding:2px 10px;border-radius:999px;">
                    {user['role']}
                </span>
                <span style="color:#FCA5A5;font-size:0.8rem;">{bell}</span>
            </div>
        </div>
        """)
        st.divider()

        # ── navigation ────────────────────────────────────────────────────────
        _render_html(
            '<div style="font-size:0.68rem;color:rgba(255,255,255,0.4);'
            'letter-spacing:1.5px;text-transform:uppercase;'
            'margin-bottom:6px;">Navigation</div>'
        )

        current = st.session_state.get("page", "chat")
        pages   = _ROLE_PAGES.get(user["role"], _PAGES_ALL)

        for page_key, label in pages:
            badge = "  🔴" if (page_key == "chat" and unread > 0) else ""
            active = current == page_key
            if st.button(
                label + badge,
                key=f"nav_{page_key}",
                use_container_width=True,
                type="primary" if active else "secondary",
            ):
                st.session_state.page = page_key
                st.rerun()

        # ── logout ────────────────────────────────────────────────────────────
        st.divider()
        if st.button("🚪  Logout", use_container_width=True, key="logout_btn"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

        _render_html(
            '<div style="font-size:0.65rem;color:rgba(255,255,255,0.25);'
            'text-align:center;margin-top:12px;">v0.1.0 · MS Thesis</div>'
        )
