"""
Database Schema — HR Multi-Agent System

Three tables:
    users           — all system users (DBA, HR, Finance, IT, Other)
    leave_requests  — employee leave submissions + HR decisions
    notifications   — in-app alerts (leave submitted / approved / rejected)

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
University: Bahria University Islamabad
"""

# ── users ─────────────────────────────────────────────────────────────────────
CREATE_USERS_TABLE = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name     TEXT    NOT NULL,
    pin           TEXT    NOT NULL UNIQUE,          -- CNIC / employee ID, used as login
    password_hash TEXT    NOT NULL,
    role          TEXT    NOT NULL CHECK(role IN ('DBA', 'HR', 'Finance', 'IT', 'Other')),
    designation   TEXT    NOT NULL,
    department    TEXT    NOT NULL CHECK(department IN
                      ('Engineering', 'HR', 'Finance', 'IT', 'Admin', 'Other')),
    is_active     INTEGER NOT NULL DEFAULT 1,
    created_by    INTEGER REFERENCES users(id),     -- NULL for seed DBA
    created_at    TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""

# ── leave_requests ────────────────────────────────────────────────────────────
CREATE_LEAVE_REQUESTS_TABLE = """
CREATE TABLE IF NOT EXISTS leave_requests (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id   INTEGER NOT NULL REFERENCES users(id),
    leave_type    TEXT    NOT NULL CHECK(leave_type IN
                      ('Casual', 'Sick', 'Annual', 'Emergency', 'Other')),
    from_date     TEXT    NOT NULL,                 -- ISO format: YYYY-MM-DD
    to_date       TEXT    NOT NULL,
    reason        TEXT,
    status        TEXT    NOT NULL DEFAULT 'PENDING'
                      CHECK(status IN ('PENDING', 'APPROVED', 'REJECTED')),
    reviewed_by   INTEGER REFERENCES users(id),     -- HR user who acted
    reviewed_at   TEXT,
    hr_comments   TEXT,
    submitted_at  TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""

# ── notifications ─────────────────────────────────────────────────────────────
CREATE_NOTIFICATIONS_TABLE = """
CREATE TABLE IF NOT EXISTS notifications (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    recipient_id  INTEGER NOT NULL REFERENCES users(id),
    message       TEXT    NOT NULL,
    is_read       INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""

# ── indexes ───────────────────────────────────────────────────────────────────
CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_users_pin         ON users(pin);",
    "CREATE INDEX IF NOT EXISTS idx_leaves_employee   ON leave_requests(employee_id);",
    "CREATE INDEX IF NOT EXISTS idx_leaves_status     ON leave_requests(status);",
    "CREATE INDEX IF NOT EXISTS idx_notifs_recipient  ON notifications(recipient_id);",
    "CREATE INDEX IF NOT EXISTS idx_notifs_unread     ON notifications(recipient_id, is_read);",
]

# ── all DDL in order ──────────────────────────────────────────────────────────
ALL_TABLES = [
    CREATE_USERS_TABLE,
    CREATE_LEAVE_REQUESTS_TABLE,
    CREATE_NOTIFICATIONS_TABLE,
]

# ── valid values (shared across DB layer + UI) ────────────────────────────────
ROLES        = ["DBA", "HR", "Finance", "IT", "Other"]
DEPARTMENTS  = ["Engineering", "HR", "Finance", "IT", "Admin", "Other"]
LEAVE_TYPES  = ["Casual", "Sick", "Annual", "Emergency", "Other"]
LEAVE_STATUS = ["PENDING", "APPROVED", "REJECTED"]
