"""
DBA Pages — Add Employee + Manage Employees

Author: Hassam Kafeel
"""
from __future__ import annotations

import streamlit as st

from app.style import role_badge, status_pill, BU_NAVY, BU_GOLD
from src.db.database import db
from src.db.models import ROLES, DEPARTMENTS


# ══════════════════════════════════════════════════════════════════════════════
# ADD EMPLOYEE
# ══════════════════════════════════════════════════════════════════════════════

def show_add_employee() -> None:
    st.markdown('<div class="page-title">➕ Add New Employee</div>',
                unsafe_allow_html=True)

    with st.form("add_employee_form", clear_on_submit=True):
        col1, col2 = st.columns(2)

        with col1:
            full_name   = st.text_input("Full Name *", placeholder="e.g. Dr. Sumaira Kausar")
            pin         = st.text_input("PIN / CNIC *", placeholder="e.g. 42201-1234567-8")
            designation = st.text_input("Designation *", placeholder="e.g. HR Manager")

        with col2:
            role        = st.selectbox("Role *", ROLES)
            department  = st.selectbox("Department *", DEPARTMENTS)
            password    = st.text_input("Initial Password *", type="password",
                                        placeholder="Min 6 characters")

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("Create Account",
                                          use_container_width=True,
                                          type="primary")

    if submitted:
        errors = []
        if not full_name.strip():
            errors.append("Full name is required.")
        if not pin.strip():
            errors.append("PIN / CNIC is required.")
        if not designation.strip():
            errors.append("Designation is required.")
        if len(password) < 6:
            errors.append("Password must be at least 6 characters.")
        if db.get_user_by_pin(pin.strip()):
            errors.append(f"PIN '{pin.strip()}' is already registered.")

        if errors:
            for e in errors:
                st.error(e)
        else:
            try:
                user_id = db.create_user(
                    full_name=full_name.strip(),
                    pin=pin.strip(),
                    password=password,
                    role=role,
                    designation=designation.strip(),
                    department=department,
                    created_by=st.session_state.user["id"],
                    plain_password=password,
                )
                st.success(
                    f"Account created for **{full_name.strip()}** "
                    f"(ID: {user_id}) | Role: {role} | "
                    f"Login PIN: `{pin.strip()}`"
                )
            except Exception as exc:
                st.error(f"Failed to create user: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# MANAGE EMPLOYEES
# ══════════════════════════════════════════════════════════════════════════════

def show_manage_employees() -> None:
    st.markdown('<div class="page-title">👥 Manage Employees</div>',
                unsafe_allow_html=True)

    users       = db.get_all_users()
    credentials = db.get_all_credentials()   # {user_id: plain_password}

    # ── filters ───────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        search = st.text_input("Search by name or PIN", placeholder="Type to filter...")
    with col2:
        role_filter = st.selectbox("Filter by role", ["All"] + ROLES)
    with col3:
        status_filter = st.selectbox("Status", ["All", "Active", "Inactive"])

    # apply filters
    filtered = users
    if search:
        q = search.lower()
        filtered = [u for u in filtered
                    if q in u["full_name"].lower() or q in u["pin"]]
    if role_filter != "All":
        filtered = [u for u in filtered if u["role"] == role_filter]
    if status_filter == "Active":
        filtered = [u for u in filtered if u["is_active"] == 1]
    elif status_filter == "Inactive":
        filtered = [u for u in filtered if u["is_active"] == 0]

    st.markdown(f"**{len(filtered)}** user(s) found")
    st.divider()

    if not filtered:
        st.info("No users match the current filters.")
        return

    # ── user cards ────────────────────────────────────────────────────────────
    current_user_id = st.session_state.user["id"]

    for user in filtered:
        is_active = user["is_active"] == 1
        is_self   = user["id"] == current_user_id

        with st.expander(
            f"{'🟢' if is_active else '🔴'}  "
            f"{user['full_name']}  —  {user['designation']}  |  {user['department']}",
            expanded=False,
        ):
            c1, c2, c3 = st.columns([2, 2, 1])
            plain_pw = credentials.get(user["id"], "—")
            with c1:
                st.markdown(f"**PIN:** `{user['pin']}`")
                st.markdown(f"**Password:** `{plain_pw}`")
                st.markdown(f"**Role:** {user['role']}")
            with c2:
                st.markdown(f"**Designation:** {user['designation']}")
                st.markdown(f"**Department:** {user['department']}")
                st.markdown(f"**Status:** {'Active' if is_active else 'Inactive'}")
                st.markdown(f"**Created:** {user['created_at'][:10]}")
            with c3:
                if not is_self:
                    if is_active:
                        if st.button("Deactivate",
                                     key=f"deact_{user['id']}",
                                     type="secondary"):
                            db.deactivate_user(user["id"])
                            st.warning(f"{user['full_name']} deactivated.")
                            st.rerun()
                    else:
                        if st.button("Reactivate",
                                     key=f"react_{user['id']}",
                                     type="primary"):
                            db.reactivate_user(user["id"])
                            st.success(f"{user['full_name']} reactivated.")
                            st.rerun()
                else:
                    st.caption("(your account)")
