"""
Shared CSS + styling helpers for the Streamlit app.

Author: Hassam Kafeel
"""
from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

# ── brand colours ─────────────────────────────────────────────────────────────
BU_NAVY   = "#1B2A6B"
BU_GOLD   = "#C9A84C"
BU_LIGHT  = "#EEF2FF"
DANGER    = "#DC2626"
SUCCESS   = "#16A34A"
WARNING   = "#D97706"


def _img_to_b64(path: Path) -> str | None:
    if path.exists():
        return base64.b64encode(path.read_bytes()).decode()
    return None


def inject_global_css() -> None:
    """
    Inject global CSS — call once from main.py on every render.
    This is the ONLY CSS that runs on the logged-in pages.
    """
    st.markdown("""
    <style>
        /* ── hide chrome ──────────────────────────────────────────────────── */
        #MainMenu { visibility: hidden; }
        footer     { visibility: hidden; }
        /* hide only the deploy/hamburger section of the header,
           NOT the whole header — otherwise the sidebar toggle disappears */
        header [data-testid="stToolbar"]     { visibility: hidden; }
        header [data-testid="stDecoration"]  { visibility: hidden; }
        /* keep sidebar expand/collapse buttons always accessible */
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapseButton"] {
            visibility: visible !important;
            opacity: 1 !important;
        }

        /* ── scrollbar ────────────────────────────────────────────────────── */
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: #f1f5f9; }
        ::-webkit-scrollbar-thumb { background: #94a3b8; border-radius: 3px; }

        /* ── SIDEBAR styling (DO NOT touch display/visibility/transform) ──── */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1B2A6B 0%, #0f1a45 100%) !important;
        }
        [data-testid="stSidebar"] > div,
        [data-testid="stSidebarContent"] {
            background: transparent !important;
        }
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] small,
        [data-testid="stSidebar"] button,
        [data-testid="stSidebar"] a,
        [data-testid="stSidebar"] .stMarkdown {
            color: white !important;
        }
        [data-testid="stSidebar"] hr {
            border-color: rgba(255,255,255,0.2) !important;
        }
        [data-testid="stSidebar"] .stButton > button {
            background: rgba(255,255,255,0.08) !important;
            border: 1px solid rgba(255,255,255,0.15) !important;
            color: white !important;
            border-radius: 8px !important;
            margin-bottom: 4px !important;
            text-align: left !important;
            padding: 10px 14px !important;
            transition: background 0.2s;
        }
        [data-testid="stSidebar"] .stButton > button:hover {
            background: rgba(201,168,76,0.30) !important;
            border-color: #C9A84C !important;
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"],
        [data-testid="stSidebar"] .stButton > button:focus {
            background: rgba(201,168,76,0.45) !important;
            border-color: #C9A84C !important;
        }

        /* ── main content ─────────────────────────────────────────────────── */
        .main .block-container {
            padding-top: 1.5rem;
            max-width: 1100px;
        }

        /* ── cards ────────────────────────────────────────────────────────── */
        .bu-card {
            background: white;
            border-radius: 12px;
            padding: 24px;
            box-shadow: 0 2px 12px rgba(0,0,0,0.08);
            margin-bottom: 16px;
        }

        /* ── badges ───────────────────────────────────────────────────────── */
        .badge {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
        }
        .badge-dba     { background:#1B2A6B; color:white; }
        .badge-hr      { background:#7C3AED; color:white; }
        .badge-finance { background:#065F46; color:white; }
        .badge-it      { background:#0369A1; color:white; }
        .badge-other   { background:#6B7280; color:white; }

        /* ── leave status pills ───────────────────────────────────────────── */
        .status-pending  { background:#FEF3C7; color:#92400E; }
        .status-approved { background:#D1FAE5; color:#065F46; }
        .status-rejected { background:#FEE2E2; color:#991B1B; }

        /* ── chat bubbles ─────────────────────────────────────────────────── */
        .chat-user {
            background: #1B2A6B;
            color: white;
            border-radius: 18px 18px 4px 18px;
            padding: 10px 16px;
            margin: 6px 0;
            max-width: 75%;
            margin-left: auto;
        }
        .chat-bot {
            background: #F1F5F9;
            color: #1e293b;
            border-radius: 18px 18px 18px 4px;
            padding: 10px 16px;
            margin: 6px 0;
            max-width: 75%;
        }

        /* ── page title ───────────────────────────────────────────────────── */
        .page-title {
            font-size: 1.6rem;
            font-weight: 700;
            color: #1B2A6B;
            border-bottom: 3px solid #C9A84C;
            padding-bottom: 8px;
            margin-bottom: 20px;
        }
    </style>
    """, unsafe_allow_html=True)


def login_page_css() -> None:
    """Full-screen background for the login page only."""
    static_img = Path(__file__).resolve().parent / "static" / "bu_building.jpg"

    if static_img.exists():
        bg_css  = ".stApp { background: url('/app/static/bu_building.jpg') center/cover no-repeat fixed !important; }"
        overlay = "background: rgba(236, 240, 255, 0.55);"
    else:
        bg_css  = ".stApp { background: linear-gradient(145deg, #EEF2FF 0%, #E0E7FF 50%, #DBEAFE 100%) !important; }"
        overlay = "background: rgba(236, 240, 255, 0.0);"

    st.markdown(f"""
    <style>
        {bg_css}
        .stApp::before {{
            content: '';
            position: fixed;
            inset: 0;
            {overlay}
            z-index: 0;
        }}
        .main .block-container {{ position: relative; z-index: 1; }}
        #MainMenu, footer, header {{ visibility: hidden; }}
        /* hide only the sidebar toggle arrows on the login page — do not
           touch sidebar width/display/visibility to avoid breaking post-login state */
        [data-testid="stExpandSidebarButton"]  {{ display: none !important; }}
        [data-testid="stSidebarCollapseButton"]{{ display: none !important; }}
    </style>
    """, unsafe_allow_html=True)


def logo_html(size: int = 90) -> str:
    b64 = _img_to_b64(ASSETS_DIR / "bahria-university-logo.png")
    if b64:
        return (
            f'<img src="data:image/png;base64,{b64}" '
            f'width="{size}" style="border-radius:50%;" />'
        )
    return (
        f'<div style="width:{size}px;height:{size}px;border-radius:50%;'
        f'background:#C9A84C;display:flex;align-items:center;'
        f'justify-content:center;margin:auto;">'
        f'<span style="color:#1B2A6B;font-weight:900;font-size:{size//3}px;">BU</span>'
        f'</div>'
    )


def role_badge(role: str) -> str:
    cls = f"badge badge-{role.lower()}"
    return f'<span class="{cls}">{role}</span>'


def status_pill(status: str) -> str:
    cls = f"badge status-{status.lower()}"
    return f'<span class="{cls}">{status}</span>'
