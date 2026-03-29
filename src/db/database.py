"""
Database Manager — HR Multi-Agent System

Single class (DatabaseManager) handles all SQLite operations.
Seeded with the DBA account on first run.

Usage:
    from src.db.database import db   # use the singleton

    user = db.verify_login("01-249232-009", "Hassam@1")
    leave_id = db.submit_leave(employee_id=2, leave_type="Sick",
                               from_date="2026-04-10", to_date="2026-04-12",
                               reason="Doctor appointment")

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
University: Bahria University Islamabad
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import bcrypt

from src.db.models import (
    ALL_TABLES, CREATE_INDEXES,
    ROLES, DEPARTMENTS, LEAVE_TYPES,
)
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

DB_PATH = Config.DATA_DIR / "hr_system.db"

# ── seed DBA account ──────────────────────────────────────────────────────────
_SEED_DBA = {
    "full_name":   "Hassam Kafeel",
    "pin":         "01-249232-009",
    "password":    "Hassam@1",
    "role":        "DBA",
    "designation": "System Administrator",
    "department":  "Engineering",
}


# ── helpers ───────────────────────────────────────────────────────────────────

def _hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt()).decode()


def _check_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode(), hashed.encode())


def _row_to_dict(cursor: sqlite3.Cursor, row: tuple) -> dict:
    return {col[0]: val for col, val in zip(cursor.description, row)}


# ── manager ───────────────────────────────────────────────────────────────────

class DatabaseManager:
    """
    All database operations for the HR system.

    Thread safety: each call opens its own connection (SQLite WAL mode).
    The module-level singleton `db` is shared across the Streamlit app.
    """

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self._path = db_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._seed_dba()
        logger.info(f"DatabaseManager ready — {self._path}")

    # ── connection ────────────────────────────────────────────────────────────

    @contextmanager
    def _conn(self):
        con = sqlite3.connect(str(self._path))
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA foreign_keys=ON;")
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    # ── init & seed ───────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        with self._conn() as con:
            for ddl in ALL_TABLES:
                con.execute(ddl)
            for idx in CREATE_INDEXES:
                con.execute(idx)
        logger.debug("Schema initialised")

    def _seed_dba(self) -> None:
        if self.get_user_by_pin(_SEED_DBA["pin"]):
            return
        self.create_user(
            full_name=_SEED_DBA["full_name"],
            pin=_SEED_DBA["pin"],
            password=_SEED_DBA["password"],
            role=_SEED_DBA["role"],
            designation=_SEED_DBA["designation"],
            department=_SEED_DBA["department"],
            created_by=None,
        )
        logger.info("Seed DBA account created — Hassam Kafeel")

    # ══════════════════════════════════════════════════════════════════════════
    # USER OPERATIONS
    # ══════════════════════════════════════════════════════════════════════════

    def create_user(
        self,
        full_name: str,
        pin: str,
        password: str,
        role: str,
        designation: str,
        department: str,
        created_by: int | None,
    ) -> int:
        """Create a new user. Returns new user id."""
        if role not in ROLES:
            raise ValueError(f"Invalid role '{role}'. Must be one of {ROLES}")
        if department not in DEPARTMENTS:
            raise ValueError(f"Invalid department '{department}'. Must be one of {DEPARTMENTS}")

        pw_hash = _hash_password(password)
        with self._conn() as con:
            cur = con.execute(
                """
                INSERT INTO users (full_name, pin, password_hash, role,
                                   designation, department, created_by)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (full_name, pin.strip(), pw_hash, role,
                 designation, department, created_by),
            )
        logger.info(f"User created: {full_name} | role={role} | pin={pin}")
        return cur.lastrowid

    def get_user_by_pin(self, pin: str) -> dict | None:
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM users WHERE pin = ? AND is_active = 1",
                (pin.strip(),),
            ).fetchone()
        return dict(row) if row else None

    def get_user_by_id(self, user_id: int) -> dict | None:
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_all_users(self) -> list[dict]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT * FROM users ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_active_users_by_role(self, role: str) -> list[dict]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT * FROM users WHERE role = ? AND is_active = 1",
                (role,),
            ).fetchall()
        return [dict(r) for r in rows]

    def verify_login(self, pin: str, password: str) -> dict | None:
        """
        Verify PIN + password. Returns user dict on success, None on failure.
        """
        user = self.get_user_by_pin(pin)
        if not user:
            return None
        if _check_password(password, user["password_hash"]):
            logger.info(f"Login OK: {user['full_name']} ({user['role']})")
            return user
        logger.warning(f"Login failed for PIN {pin} — wrong password")
        return None

    def change_password(self, user_id: int, new_password: str) -> None:
        pw_hash = _hash_password(new_password)
        with self._conn() as con:
            con.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (pw_hash, user_id),
            )
        logger.info(f"Password changed for user_id={user_id}")

    def deactivate_user(self, user_id: int) -> None:
        with self._conn() as con:
            con.execute(
                "UPDATE users SET is_active = 0 WHERE id = ?", (user_id,)
            )
        logger.info(f"User deactivated: id={user_id}")

    def reactivate_user(self, user_id: int) -> None:
        with self._conn() as con:
            con.execute(
                "UPDATE users SET is_active = 1 WHERE id = ?", (user_id,)
            )
        logger.info(f"User reactivated: id={user_id}")

    # ══════════════════════════════════════════════════════════════════════════
    # LEAVE OPERATIONS
    # ══════════════════════════════════════════════════════════════════════════

    def submit_leave(
        self,
        employee_id: int,
        leave_type: str,
        from_date: str,
        to_date: str,
        reason: str = "",
    ) -> int:
        """
        Submit a leave request. Automatically notifies all active HR users.
        Returns new leave request id.
        """
        if leave_type not in LEAVE_TYPES:
            raise ValueError(f"Invalid leave_type '{leave_type}'. Must be one of {LEAVE_TYPES}")

        with self._conn() as con:
            cur = con.execute(
                """
                INSERT INTO leave_requests
                    (employee_id, leave_type, from_date, to_date, reason)
                VALUES (?, ?, ?, ?, ?)
                """,
                (employee_id, leave_type, from_date, to_date, reason),
            )
            leave_id = cur.lastrowid

        employee = self.get_user_by_id(employee_id)
        emp_name = employee["full_name"] if employee else f"User #{employee_id}"
        message  = (
            f"{emp_name} requested {leave_type} leave "
            f"from {from_date} to {to_date}."
        )
        self._notify_role("HR", message)
        logger.info(f"Leave submitted: id={leave_id} by employee_id={employee_id}")
        return leave_id

    def get_leaves_by_employee(self, employee_id: int) -> list[dict]:
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT lr.*,
                       u.full_name  AS reviewer_name
                FROM   leave_requests lr
                LEFT JOIN users u ON u.id = lr.reviewed_by
                WHERE  lr.employee_id = ?
                ORDER  BY lr.submitted_at DESC
                """,
                (employee_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_leaves(self) -> list[dict]:
        """All leave requests with employee + reviewer names. For HR/DBA."""
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT lr.*,
                       emp.full_name  AS employee_name,
                       emp.department AS employee_department,
                       emp.designation AS employee_designation,
                       rev.full_name  AS reviewer_name
                FROM   leave_requests lr
                JOIN   users emp ON emp.id = lr.employee_id
                LEFT JOIN users rev ON rev.id = lr.reviewed_by
                ORDER  BY lr.submitted_at DESC
                """,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_pending_leaves(self) -> list[dict]:
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT lr.*,
                       emp.full_name   AS employee_name,
                       emp.department  AS employee_department,
                       emp.designation AS employee_designation
                FROM   leave_requests lr
                JOIN   users emp ON emp.id = lr.employee_id
                WHERE  lr.status = 'PENDING'
                ORDER  BY lr.submitted_at ASC
                """,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_leave_by_id(self, leave_id: int) -> dict | None:
        with self._conn() as con:
            row = con.execute(
                """
                SELECT lr.*,
                       emp.full_name   AS employee_name,
                       emp.department  AS employee_department,
                       emp.designation AS employee_designation,
                       rev.full_name   AS reviewer_name
                FROM   leave_requests lr
                JOIN   users emp ON emp.id = lr.employee_id
                LEFT JOIN users rev ON rev.id = lr.reviewed_by
                WHERE  lr.id = ?
                """,
                (leave_id,),
            ).fetchone()
        return dict(row) if row else None

    def approve_leave(
        self, leave_id: int, reviewed_by: int, comments: str = ""
    ) -> None:
        self._update_leave_status(leave_id, "APPROVED", reviewed_by, comments)
        leave    = self.get_leave_by_id(leave_id)
        reviewer = self.get_user_by_id(reviewed_by)
        if leave and reviewer:
            msg = (
                f"Your {leave['leave_type']} leave "
                f"({leave['from_date']} to {leave['to_date']}) "
                f"was APPROVED by {reviewer['full_name']}."
                + (f" Note: {comments}" if comments else "")
            )
            self.create_notification(leave["employee_id"], msg)
        logger.info(f"Leave {leave_id} approved by user {reviewed_by}")

    def reject_leave(
        self, leave_id: int, reviewed_by: int, comments: str = ""
    ) -> None:
        self._update_leave_status(leave_id, "REJECTED", reviewed_by, comments)
        leave    = self.get_leave_by_id(leave_id)
        reviewer = self.get_user_by_id(reviewed_by)
        if leave and reviewer:
            msg = (
                f"Your {leave['leave_type']} leave "
                f"({leave['from_date']} to {leave['to_date']}) "
                f"was REJECTED by {reviewer['full_name']}."
                + (f" Reason: {comments}" if comments else "")
            )
            self.create_notification(leave["employee_id"], msg)
        logger.info(f"Leave {leave_id} rejected by user {reviewed_by}")

    def _update_leave_status(
        self,
        leave_id: int,
        status: str,
        reviewed_by: int,
        comments: str,
    ) -> None:
        with self._conn() as con:
            con.execute(
                """
                UPDATE leave_requests
                SET    status = ?, reviewed_by = ?,
                       reviewed_at = datetime('now', 'localtime'),
                       hr_comments = ?
                WHERE  id = ?
                """,
                (status, reviewed_by, comments, leave_id),
            )

    # ══════════════════════════════════════════════════════════════════════════
    # NOTIFICATION OPERATIONS
    # ══════════════════════════════════════════════════════════════════════════

    def create_notification(self, recipient_id: int, message: str) -> int:
        with self._conn() as con:
            cur = con.execute(
                "INSERT INTO notifications (recipient_id, message) VALUES (?, ?)",
                (recipient_id, message),
            )
        return cur.lastrowid

    def get_unread_notifications(self, user_id: int) -> list[dict]:
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT * FROM notifications
                WHERE  recipient_id = ? AND is_read = 0
                ORDER  BY created_at DESC
                """,
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_notifications(self, user_id: int) -> list[dict]:
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT * FROM notifications
                WHERE  recipient_id = ?
                ORDER  BY created_at DESC
                LIMIT  50
                """,
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_notification_read(self, notif_id: int) -> None:
        with self._conn() as con:
            con.execute(
                "UPDATE notifications SET is_read = 1 WHERE id = ?",
                (notif_id,),
            )

    def mark_all_notifications_read(self, user_id: int) -> None:
        with self._conn() as con:
            con.execute(
                "UPDATE notifications SET is_read = 1 WHERE recipient_id = ?",
                (user_id,),
            )

    def unread_count(self, user_id: int) -> int:
        with self._conn() as con:
            row = con.execute(
                "SELECT COUNT(*) FROM notifications WHERE recipient_id = ? AND is_read = 0",
                (user_id,),
            ).fetchone()
        return row[0] if row else 0

    # ── internal helper ───────────────────────────────────────────────────────

    def _notify_role(self, role: str, message: str) -> None:
        """Send a notification to all active users of a given role."""
        hr_users = self.get_active_users_by_role(role)
        for user in hr_users:
            self.create_notification(user["id"], message)


# ── module-level singleton ────────────────────────────────────────────────────
db = DatabaseManager()
