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

import json as _json

from src.db.models import (
    ALL_TABLES, CREATE_INDEXES,
    ROLES, DEPARTMENTS, LEAVE_TYPES, EMPLOYMENT_STATUSES,
    LEAVE_ENTITLEMENTS,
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
            self._migrate(con)
        logger.debug("Schema initialised")

    def _migrate(self, con: "sqlite3.Connection") -> None:
        """Add columns / tables introduced after initial schema (safe to re-run)."""
        existing_cols = {
            row[1] for row in con.execute("PRAGMA table_info(users)").fetchall()
        }
        if "employment_status" not in existing_cols:
            con.execute(
                "ALTER TABLE users ADD COLUMN employment_status TEXT "
                "NOT NULL DEFAULT 'Permanent'"
            )
            logger.info("Migration: added users.employment_status")

        # weight_feedback table — added in thesis v2 (true-agent upgrade)
        existing_tables = {
            row[0] for row in
            con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "weight_feedback" not in existing_tables:
            from src.db.models import CREATE_WEIGHT_FEEDBACK_TABLE
            con.execute(CREATE_WEIGHT_FEEDBACK_TABLE)
            logger.info("Migration: created weight_feedback table")

        if "candidates" not in existing_tables:
            from src.db.models import CREATE_CANDIDATES_TABLE
            con.execute(CREATE_CANDIDATES_TABLE)
            logger.info("Migration: created candidates table")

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
        plain_password: str | None = None,
        employment_status: str = "Permanent",
    ) -> int:
        """Create a new user and initialise their leave balance. Returns new user id."""
        if role not in ROLES:
            raise ValueError(f"Invalid role '{role}'. Must be one of {ROLES}")
        if department not in DEPARTMENTS:
            raise ValueError(f"Invalid department '{department}'. Must be one of {DEPARTMENTS}")
        if employment_status not in EMPLOYMENT_STATUSES:
            raise ValueError(f"Invalid employment_status '{employment_status}'. Must be one of {EMPLOYMENT_STATUSES}")

        pw_hash = _hash_password(password)
        with self._conn() as con:
            cur = con.execute(
                """
                INSERT INTO users (full_name, pin, password_hash, role,
                                   designation, department, employment_status, created_by)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (full_name, pin.strip(), pw_hash, role,
                 designation, department, employment_status, created_by),
            )
            new_id = cur.lastrowid
            # Initialise leave balance based on employment status policy
            entitlement = LEAVE_ENTITLEMENTS.get(employment_status, LEAVE_ENTITLEMENTS["Permanent"])
            con.execute(
                """
                INSERT OR IGNORE INTO leave_balance
                    (employee_id, annual, casual, sick, emergency, other)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (new_id, entitlement["Annual"], entitlement["Casual"],
                 entitlement["Sick"], entitlement["Emergency"], entitlement["Other"]),
            )

        if plain_password:
            self.store_credential(new_id, plain_password)
        logger.info(f"User created: {full_name} | role={role} | status={employment_status} | pin={pin}")
        return new_id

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
        self.store_credential(user_id, new_password)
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

    def cancel_leave(self, leave_id: int, cancelled_by: int) -> None:
        """
        Cancel a PENDING leave request. Marks as REJECTED with a cancellation note.
        Does NOT deduct balance (never was approved). Notifies the employee.
        """
        self._update_leave_status(leave_id, "REJECTED", cancelled_by, "Cancelled by employee")
        leave = self.get_leave_by_id(leave_id)
        if leave:
            self.create_notification(
                leave["employee_id"],
                f"Your {leave['leave_type']} leave request "
                f"({leave['from_date']} to {leave['to_date']}) has been cancelled."
            )
        logger.info(f"Leave {leave_id} cancelled by user {cancelled_by}")

    def get_team_leaves(
        self,
        department: str,
        from_date: str,
        to_date: str,
    ) -> list[dict]:
        """
        Return all PENDING or APPROVED leave requests for employees in a given
        department that overlap with the specified date range.
        Used by LeaveAgent to detect team availability conflicts.
        """
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT lr.*,
                       emp.full_name   AS employee_name,
                       emp.department  AS employee_department,
                       emp.designation AS employee_designation
                FROM   leave_requests lr
                JOIN   users emp ON emp.id = lr.employee_id
                WHERE  emp.department = ?
                  AND  lr.status IN ('PENDING', 'APPROVED')
                  AND  lr.from_date <= ?
                  AND  lr.to_date   >= ?
                ORDER  BY lr.from_date ASC
                """,
                (department, to_date, from_date),
            ).fetchall()
        return [dict(r) for r in rows]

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
    # LEAVE BALANCE OPERATIONS
    # ══════════════════════════════════════════════════════════════════════════

    def get_leave_balance(self, employee_id: int) -> dict | None:
        """Return the leave balance row for an employee, or None if not initialised."""
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM leave_balance WHERE employee_id = ?",
                (employee_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_all_leave_balances(self) -> list[dict]:
        """All employees' leave balances with name/department. For HR/DBA view."""
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT lb.*,
                       u.full_name        AS employee_name,
                       u.department       AS department,
                       u.designation      AS designation,
                       u.employment_status AS employment_status
                FROM   leave_balance lb
                JOIN   users u ON u.id = lb.employee_id
                WHERE  u.is_active = 1
                ORDER  BY u.full_name ASC
                """,
            ).fetchall()
        return [dict(r) for r in rows]

    def ensure_leave_balance(self, employee_id: int, employment_status: str = "Permanent") -> None:
        """
        Create a leave_balance row for an existing employee if one does not exist.
        Safe to call multiple times (uses INSERT OR IGNORE).
        """
        entitlement = LEAVE_ENTITLEMENTS.get(employment_status, LEAVE_ENTITLEMENTS["Permanent"])
        with self._conn() as con:
            con.execute(
                """
                INSERT OR IGNORE INTO leave_balance
                    (employee_id, annual, casual, sick, emergency, other)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (employee_id, entitlement["Annual"], entitlement["Casual"],
                 entitlement["Sick"], entitlement["Emergency"], entitlement["Other"]),
            )

    def deduct_leave_balance(self, employee_id: int, leave_type: str, days: int) -> None:
        """Deduct days from an employee's balance. Called on leave approval."""
        col_map = {"Annual": "annual", "Casual": "casual", "Sick": "sick",
                   "Emergency": "emergency", "Other": "other"}
        col = col_map.get(leave_type)
        if not col:
            return
        with self._conn() as con:
            con.execute(
                f"UPDATE leave_balance SET {col} = MAX(0, {col} - ?), "
                f"updated_at = datetime('now','localtime') WHERE employee_id = ?",
                (days, employee_id),
            )
        logger.info(f"Leave balance deducted: employee={employee_id} type={leave_type} days={days}")

    def restore_leave_balance(self, employee_id: int, leave_type: str, days: int) -> None:
        """Restore days to an employee's balance. Called on leave rejection/cancellation."""
        col_map = {"Annual": "annual", "Casual": "casual", "Sick": "sick",
                   "Emergency": "emergency", "Other": "other"}
        col = col_map.get(leave_type)
        if not col:
            return
        with self._conn() as con:
            con.execute(
                f"UPDATE leave_balance SET {col} = {col} + ?, "
                f"updated_at = datetime('now','localtime') WHERE employee_id = ?",
                (days, employee_id),
            )
        logger.info(f"Leave balance restored: employee={employee_id} type={leave_type} days={days}")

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

    # ══════════════════════════════════════════════════════════════════════════
    # CREDENTIALS (DBA view only)
    # ══════════════════════════════════════════════════════════════════════════

    def store_credential(self, user_id: int, plain_password: str) -> None:
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO user_credentials (user_id, plain_password)
                VALUES (?, ?)
                ON CONFLICT(user_id) DO UPDATE SET plain_password = excluded.plain_password
                """,
                (user_id, plain_password),
            )

    def get_credential(self, user_id: int) -> str | None:
        with self._conn() as con:
            row = con.execute(
                "SELECT plain_password FROM user_credentials WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return row["plain_password"] if row else None

    def get_all_credentials(self) -> dict[int, str]:
        """Return {user_id: plain_password} map — for DBA page only."""
        with self._conn() as con:
            rows = con.execute("SELECT user_id, plain_password FROM user_credentials").fetchall()
        return {r["user_id"]: r["plain_password"] for r in rows}

    # ══════════════════════════════════════════════════════════════════════════
    # SALARY CONFIG
    # ══════════════════════════════════════════════════════════════════════════

    def upsert_salary_config(
        self, employee_id: int, basic: float, allowances: float, deductions: float
    ) -> None:
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO salary_config (employee_id, basic_salary, allowances, deductions, updated_at)
                VALUES (?, ?, ?, ?, datetime('now', 'localtime'))
                ON CONFLICT(employee_id) DO UPDATE SET
                    basic_salary = excluded.basic_salary,
                    allowances   = excluded.allowances,
                    deductions   = excluded.deductions,
                    updated_at   = excluded.updated_at
                """,
                (employee_id, basic, allowances, deductions),
            )

    def get_all_salary_configs(self) -> list[dict]:
        """All active employees with salary details."""
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT u.id, u.full_name, u.designation, u.department, u.role,
                       sc.basic_salary, sc.allowances, sc.deductions,
                       (sc.basic_salary + sc.allowances - sc.deductions) AS net_salary,
                       sc.updated_at
                FROM   users u
                JOIN   salary_config sc ON sc.employee_id = u.id
                WHERE  u.is_active = 1
                ORDER  BY u.department, u.full_name
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_salary_config(self, employee_id: int) -> dict | None:
        with self._conn() as con:
            row = con.execute(
                """
                SELECT u.id, u.full_name, u.designation, u.department,
                       sc.basic_salary, sc.allowances, sc.deductions,
                       (sc.basic_salary + sc.allowances - sc.deductions) AS net_salary
                FROM   users u
                JOIN   salary_config sc ON sc.employee_id = u.id
                WHERE  u.id = ?
                """,
                (employee_id,),
            ).fetchone()
        return dict(row) if row else None

    # ══════════════════════════════════════════════════════════════════════════
    # PAYROLL
    # ══════════════════════════════════════════════════════════════════════════

    def is_payroll_processed(self, month: str) -> bool:
        with self._conn() as con:
            row = con.execute(
                "SELECT COUNT(*) FROM payroll_records WHERE month = ?", (month,)
            ).fetchone()
        return row[0] > 0

    def run_payroll(self, month: str, processed_by: int) -> list[dict]:
        """
        Process payroll for all active employees for the given month (YYYY-MM).
        Returns list of processed records with employee details.
        """
        employees = self.get_all_salary_configs()
        if not employees:
            return []

        records = []
        with self._conn() as con:
            for emp in employees:
                net = emp["basic_salary"] + emp["allowances"] - emp["deductions"]
                con.execute(
                    """
                    INSERT OR IGNORE INTO payroll_records
                        (employee_id, month, basic_salary, allowances, deductions, net_salary, processed_by)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (emp["id"], month, emp["basic_salary"], emp["allowances"],
                     emp["deductions"], net, processed_by),
                )
                records.append({
                    "employee_name": emp["full_name"],
                    "department":    emp["department"],
                    "designation":   emp["designation"],
                    "basic_salary":  emp["basic_salary"],
                    "allowances":    emp["allowances"],
                    "deductions":    emp["deductions"],
                    "net_salary":    net,
                })

        # notify all employees
        for emp in employees:
            self.create_notification(
                emp["id"],
                f"Your salary for {month} has been processed. "
                f"Net amount: Rs {emp['basic_salary'] + emp['allowances'] - emp['deductions']:,.0f}",
            )

        logger.info(f"Payroll processed for {month} — {len(records)} employees")
        return records

    def get_payroll_summary(self, month: str) -> list[dict]:
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT pr.*, u.full_name AS employee_name,
                       u.department, u.designation
                FROM   payroll_records pr
                JOIN   users u ON u.id = pr.employee_id
                WHERE  pr.month = ?
                ORDER  BY u.department, u.full_name
                """,
                (month,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ══════════════════════════════════════════════════════════════════════════
    # INCREMENT
    # ══════════════════════════════════════════════════════════════════════════

    def find_employee(self, name_or_pin: str) -> dict | None:
        """Find active employee by partial name (case-insensitive) or exact PIN."""
        with self._conn() as con:
            # try exact pin first
            row = con.execute(
                "SELECT * FROM users WHERE pin = ? AND is_active = 1",
                (name_or_pin.strip(),),
            ).fetchone()
            if row:
                return dict(row)
            # try partial name match
            rows = con.execute(
                "SELECT * FROM users WHERE LOWER(full_name) LIKE ? AND is_active = 1",
                (f"%{name_or_pin.strip().lower()}%",),
            ).fetchall()
        if len(rows) == 1:
            return dict(rows[0])
        if len(rows) > 1:
            return {"_multiple": [dict(r) for r in rows]}
        return None

    def give_increment(self, employee_id: int, increment_pct: float) -> dict:
        """
        Apply a percentage increment to an employee's basic salary.
        Returns a dict with old and new salary details.
        """
        config = self.get_salary_config(employee_id)
        if not config:
            raise ValueError(f"No salary config found for employee_id={employee_id}")

        old_basic = config["basic_salary"]
        new_basic = round(old_basic * (1 + increment_pct / 100), 2)
        increase  = round(new_basic - old_basic, 2)

        self.upsert_salary_config(
            employee_id,
            basic=new_basic,
            allowances=config["allowances"],
            deductions=config["deductions"],
        )
        logger.info(
            f"Increment applied: employee_id={employee_id} "
            f"{old_basic} → {new_basic} ({increment_pct}%)"
        )
        return {
            "employee_name": config["full_name"],
            "designation":   config["designation"],
            "old_basic":     old_basic,
            "new_basic":     new_basic,
            "increase":      increase,
            "pct":           increment_pct,
            "allowances":    config["allowances"],
            "deductions":    config["deductions"],
            "new_net":       new_basic + config["allowances"] - config["deductions"],
        }

    # ══════════════════════════════════════════════════════════════════════════
    # DEPARTMENT BUDGET
    # ══════════════════════════════════════════════════════════════════════════

    def upsert_budget(
        self, department: str, fiscal_year: int, allocated: float, notes: str = ""
    ) -> None:
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO department_budget (department, fiscal_year, allocated_amount, notes)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(department, fiscal_year) DO UPDATE SET
                    allocated_amount = excluded.allocated_amount,
                    notes            = excluded.notes
                """,
                (department, fiscal_year, allocated, notes),
            )

    def get_budget_status(self, department: str | None = None, fiscal_year: int = 2026) -> list[dict]:
        """
        Returns budget allocated vs spent (from processed payroll) per department.
        If department is given, returns just that one.
        """
        with self._conn() as con:
            if department:
                budgets = con.execute(
                    "SELECT * FROM department_budget WHERE department = ? AND fiscal_year = ?",
                    (department, fiscal_year),
                ).fetchall()
            else:
                budgets = con.execute(
                    "SELECT * FROM department_budget WHERE fiscal_year = ? ORDER BY department",
                    (fiscal_year,),
                ).fetchall()

        results = []
        for b in budgets:
            dept = b["department"]
            with self._conn() as con:
                spent_row = con.execute(
                    """
                    SELECT COALESCE(SUM(pr.net_salary), 0) AS spent
                    FROM   payroll_records pr
                    JOIN   users u ON u.id = pr.employee_id
                    WHERE  u.department = ? AND pr.month LIKE ?
                    """,
                    (dept, f"{fiscal_year}-%"),
                ).fetchone()
            spent     = spent_row["spent"] if spent_row else 0
            allocated = b["allocated_amount"]
            results.append({
                "department":  dept,
                "fiscal_year": fiscal_year,
                "allocated":   allocated,
                "spent":       spent,
                "remaining":   allocated - spent,
                "pct_used":    round((spent / allocated * 100), 1) if allocated else 0,
                "notes":       b["notes"],
            })
        return results

    # ══════════════════════════════════════════════════════════════════════════
    # CHAT HISTORY OPERATIONS
    # ══════════════════════════════════════════════════════════════════════════

    def save_chat_message(self, user_id: int, role: str, content: str) -> int:
        """Persist a single chat turn. role must be 'user' or 'assistant'."""
        with self._conn() as con:
            cur = con.execute(
                "INSERT INTO chat_messages (user_id, role, content) VALUES (?, ?, ?)",
                (user_id, role, content),
            )
        return cur.lastrowid

    def get_chat_history(self, user_id: int, limit: int = 100) -> list[dict]:
        """Return the last `limit` messages for a user, oldest first."""
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT role, content, created_at
                FROM   chat_messages
                WHERE  user_id = ?
                ORDER  BY id DESC
                LIMIT  ?
                """,
                (user_id, limit),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def clear_chat_history(self, user_id: int) -> None:
        """Delete all chat messages for a user (e.g. on explicit reset)."""
        with self._conn() as con:
            con.execute("DELETE FROM chat_messages WHERE user_id = ?", (user_id,))
        logger.info(f"Chat history cleared for user_id={user_id}")

    # ══════════════════════════════════════════════════════════════════════════
    # WEIGHT FEEDBACK (learning loop)
    # ══════════════════════════════════════════════════════════════════════════

    def add_weight_feedback(
        self,
        jd_text: str,
        original_weights: dict,
        corrected_weights: dict,
        corrected_by: int | None = None,
        correction_notes: str = "",
        jd_ref: str = "",
    ) -> int:
        """
        Store an HR-validated weight correction.

        The correction is embedded=0 until write_feedback_to_chroma() picks it up
        and writes it back to ChromaDB as a new few-shot document.

        Returns the new feedback row id.
        """
        with self._conn() as con:
            cur = con.execute(
                """
                INSERT INTO weight_feedback
                    (jd_text, jd_ref, original_weights, corrected_weights,
                     corrected_by, correction_notes, embedded)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    jd_text,
                    jd_ref or "",
                    _json.dumps(original_weights),
                    _json.dumps(corrected_weights),
                    corrected_by,
                    correction_notes,
                ),
            )
        feedback_id = cur.lastrowid
        logger.info(
            f"Weight feedback stored: id={feedback_id} "
            f"corrected_by={corrected_by} jd_ref={jd_ref!r}"
        )
        return feedback_id

    def get_weight_feedback(self, feedback_id: int) -> dict | None:
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM weight_feedback WHERE id = ?", (feedback_id,)
            ).fetchone()
        if not row:
            return None
        r = dict(row)
        r["original_weights"]  = _json.loads(r["original_weights"])
        r["corrected_weights"] = _json.loads(r["corrected_weights"])
        return r

    def get_unembedded_feedback(self) -> list[dict]:
        """Return all feedback rows not yet written to ChromaDB."""
        with self._conn() as con:
            rows = con.execute(
                "SELECT * FROM weight_feedback WHERE embedded = 0 ORDER BY created_at"
            ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["original_weights"]  = _json.loads(d["original_weights"])
            d["corrected_weights"] = _json.loads(d["corrected_weights"])
            result.append(d)
        return result

    def mark_feedback_embedded(self, feedback_id: int) -> None:
        """Mark a feedback row as embedded in ChromaDB."""
        with self._conn() as con:
            con.execute(
                "UPDATE weight_feedback SET embedded = 1 WHERE id = ?",
                (feedback_id,),
            )
        logger.info(f"Feedback id={feedback_id} marked as embedded")

    def get_all_weight_feedback(self) -> list[dict]:
        """Return all feedback rows (for HR dashboard review)."""
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT wf.*, u.full_name AS corrected_by_name
                FROM   weight_feedback wf
                LEFT JOIN users u ON u.id = wf.corrected_by
                ORDER  BY wf.created_at DESC
                """
            ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["original_weights"]  = _json.loads(d["original_weights"])
            d["corrected_weights"] = _json.loads(d["corrected_weights"])
            result.append(d)
        return result

    # ══════════════════════════════════════════════════════════════════════════
    # CANDIDATE OPERATIONS
    # ══════════════════════════════════════════════════════════════════════════

    def store_candidate(
        self,
        full_name: str,
        source_file: str,
        extracted_json_path: str,
        completeness_score: float,
        email: str | None = None,
        phone: str | None = None,
        linkedin: str | None = None,
        github: str | None = None,
        domain: str | None = None,
        role_applied: str | None = None,
        flags: list[str] | None = None,
        extracted_by: int | None = None,
    ) -> int:
        """
        Insert or update a candidate row. Matches on email if present,
        otherwise on source_file. Returns the candidate id.
        """
        flags_json = _json.dumps(flags or [])

        with self._conn() as con:
            # Try to find existing record by email or source_file
            existing = None
            if email:
                existing = con.execute(
                    "SELECT id FROM candidates WHERE email = ?", (email,)
                ).fetchone()
            if not existing:
                existing = con.execute(
                    "SELECT id FROM candidates WHERE source_file = ?", (source_file,)
                ).fetchone()

            if existing:
                con.execute(
                    """
                    UPDATE candidates
                    SET full_name=?, email=?, phone=?, linkedin=?, github=?,
                        domain=?, role_applied=?, extracted_json_path=?,
                        completeness_score=?, flags=?,
                        extraction_timestamp=datetime('now','localtime'),
                        extracted_by=?
                    WHERE id=?
                    """,
                    (full_name, email, phone, linkedin, github, domain,
                     role_applied, extracted_json_path, completeness_score,
                     flags_json, extracted_by, existing["id"]),
                )
                return existing["id"]
            else:
                cur = con.execute(
                    """
                    INSERT INTO candidates
                        (full_name, email, phone, linkedin, github, source_file,
                         domain, role_applied, extracted_json_path,
                         completeness_score, flags, extracted_by)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (full_name, email, phone, linkedin, github, source_file,
                     domain, role_applied, extracted_json_path,
                     completeness_score, flags_json, extracted_by),
                )
                return cur.lastrowid

    def get_candidate(self, candidate_id: int) -> dict | None:
        """Return a single candidate row as dict, or None."""
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM candidates WHERE id=?", (candidate_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["flags"] = _json.loads(d["flags"])
        return d

    def get_candidates(
        self,
        domain: str | None = None,
        role_applied: str | None = None,
    ) -> list[dict]:
        """Return all candidates, optionally filtered by domain and/or role."""
        clauses, params = [], []
        if domain:
            clauses.append("domain = ?")
            params.append(domain)
        if role_applied:
            clauses.append("role_applied = ?")
            params.append(role_applied)

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._conn() as con:
            rows = con.execute(
                f"SELECT * FROM candidates {where} ORDER BY extraction_timestamp DESC",
                params,
            ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["flags"] = _json.loads(d["flags"])
            result.append(d)
        return result

    def get_candidate_by_email(self, email: str) -> dict | None:
        """Look up a candidate by email."""
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM candidates WHERE email=?", (email,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["flags"] = _json.loads(d["flags"])
        return d

    # ── scoring results ───────────────────────────────────────────────────────

    def store_scoring_result(
        self,
        candidate_id: int | None,
        candidate_name: str,
        jd_role: str,
        jd_text: str,
        weights: dict,
        section_scores: dict,
        overall_score: float,
        fit_level: str,
        strengths: list,
        gaps: list,
        university_tier: str,
        jd_match_source: str,
        few_shot_used: bool,
        confidence: float,
        confidence_level: str,
        reasoning: str,
        scored_by: int | None = None,
    ) -> int:
        """Store a scoring result and return its ID."""
        with self._conn() as con:
            cur = con.execute(
                """INSERT INTO scoring_results
                   (candidate_id, candidate_name, jd_role, jd_text,
                    weights_json, section_scores_json, overall_score, fit_level,
                    strengths_json, gaps_json, university_tier, jd_match_source,
                    few_shot_used, confidence, confidence_level, reasoning, scored_by)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    candidate_id, candidate_name, jd_role, jd_text,
                    _json.dumps(weights), _json.dumps(section_scores),
                    round(overall_score, 4), fit_level,
                    _json.dumps(strengths), _json.dumps(gaps),
                    university_tier, jd_match_source,
                    1 if few_shot_used else 0,
                    round(confidence, 4), confidence_level, reasoning, scored_by,
                ),
            )
            result_id = cur.lastrowid
        logger.info(
            f"Scoring result stored: id={result_id} candidate={candidate_name} "
            f"role={jd_role} overall={overall_score:.2f} fit={fit_level}"
        )
        return result_id

    def get_scoring_results(
        self,
        candidate_id: int | None = None,
        fit_level: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        """Get scoring results with optional filters."""
        query = "SELECT * FROM scoring_results WHERE 1=1"
        params: list = []
        if candidate_id is not None:
            query += " AND candidate_id=?"
            params.append(candidate_id)
        if fit_level:
            query += " AND fit_level=?"
            params.append(fit_level)
        query += " ORDER BY scored_at DESC LIMIT ?"
        params.append(limit)

        with self._conn() as con:
            rows = con.execute(query, params).fetchall()

        results = []
        for row in rows:
            d = dict(row)
            d["weights"]       = _json.loads(d["weights_json"])
            d["section_scores"] = _json.loads(d["section_scores_json"])
            d["strengths"]     = _json.loads(d["strengths_json"])
            d["gaps"]          = _json.loads(d["gaps_json"])
            results.append(d)
        return results

    def store_scoring_feedback(
        self,
        scoring_result_id: int,
        original_scores: dict,
        corrected_scores: dict,
        corrected_by: int,
        hr_comments: str = "",
    ) -> int:
        """Store HR correction to a scoring result. Returns feedback ID."""
        with self._conn() as con:
            # Mark original result as corrected
            con.execute(
                "UPDATE scoring_results SET hr_corrected=1, correction_json=? WHERE id=?",
                (_json.dumps(corrected_scores), scoring_result_id),
            )
            cur = con.execute(
                """INSERT INTO scoring_feedback
                   (scoring_result_id, original_scores, corrected_scores,
                    corrected_by, hr_comments)
                   VALUES (?,?,?,?,?)""",
                (
                    scoring_result_id,
                    _json.dumps(original_scores),
                    _json.dumps(corrected_scores),
                    corrected_by,
                    hr_comments,
                ),
            )
            feedback_id = cur.lastrowid
        logger.info(
            f"Scoring feedback stored: id={feedback_id} "
            f"result_id={scoring_result_id} corrected_by={corrected_by}"
        )
        return feedback_id

    def get_unembedded_scoring_feedback(self) -> list[dict]:
        """Get scoring feedback not yet written to ChromaDB."""
        with self._conn() as con:
            rows = con.execute(
                """SELECT sf.*, sr.jd_role, sr.jd_text, sr.candidate_name,
                          sr.weights_json, sr.section_scores_json
                   FROM scoring_feedback sf
                   JOIN scoring_results sr ON sf.scoring_result_id = sr.id
                   WHERE sf.embedded=0"""
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_scoring_feedback_embedded(self, feedback_id: int) -> None:
        """Mark a feedback record as written to ChromaDB."""
        with self._conn() as con:
            con.execute(
                "UPDATE scoring_feedback SET embedded=1 WHERE id=?",
                (feedback_id,),
            )

    # ── internal helper ───────────────────────────────────────────────────────

    def _notify_role(self, role: str, message: str) -> None:
        """Send a notification to all active users of a given role."""
        hr_users = self.get_active_users_by_role(role)
        for user in hr_users:
            self.create_notification(user["id"], message)


# ── module-level singleton ────────────────────────────────────────────────────
db = DatabaseManager()
