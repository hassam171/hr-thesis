"""
Change Password Page — available to all roles.

Author: Hassam Kafeel
"""
import streamlit as st
from src.db.database import db


def show() -> None:
    st.markdown('<div class="page-title">🔑 Change Password</div>',
                unsafe_allow_html=True)

    _, col, _ = st.columns([1, 2, 1])
    with col:
        with st.form("change_pw_form", clear_on_submit=True):
            current  = st.text_input("Current Password", type="password")
            new_pw   = st.text_input("New Password", type="password",
                                     placeholder="Min 6 characters")
            confirm  = st.text_input("Confirm New Password", type="password")
            submitted = st.form_submit_button("Update Password",
                                              type="primary",
                                              use_container_width=True)

        if submitted:
            user = st.session_state.user
            if not db.verify_login(user["pin"], current):
                st.error("Current password is incorrect.")
            elif len(new_pw) < 6:
                st.error("New password must be at least 6 characters.")
            elif new_pw != confirm:
                st.error("Passwords do not match.")
            else:
                db.change_password(user["id"], new_pw)
                st.success("Password updated successfully.")
