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

# ── user_credentials (plain-text passwords — DBA view only) ──────────────────
CREATE_USER_CREDENTIALS_TABLE = """
CREATE TABLE IF NOT EXISTS user_credentials (
    user_id        INTEGER PRIMARY KEY REFERENCES users(id),
    plain_password TEXT    NOT NULL
);
"""

# ── salary_config (current salary per employee — source of truth) ─────────────
CREATE_SALARY_CONFIG_TABLE = """
CREATE TABLE IF NOT EXISTS salary_config (
    employee_id   INTEGER PRIMARY KEY REFERENCES users(id),
    basic_salary  REAL    NOT NULL DEFAULT 0,
    allowances    REAL    NOT NULL DEFAULT 0,
    deductions    REAL    NOT NULL DEFAULT 0,
    updated_at    TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""

# ── payroll_records (one row per employee per processed month) ────────────────
CREATE_PAYROLL_RECORDS_TABLE = """
CREATE TABLE IF NOT EXISTS payroll_records (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id   INTEGER NOT NULL REFERENCES users(id),
    month         TEXT    NOT NULL,               -- YYYY-MM
    basic_salary  REAL    NOT NULL,
    allowances    REAL    NOT NULL,
    deductions    REAL    NOT NULL,
    net_salary    REAL    NOT NULL,
    processed_by  INTEGER REFERENCES users(id),
    processed_at  TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
    UNIQUE(employee_id, month)
);
"""

# ── department_budget (annual budget per department) ─────────────────────────
CREATE_DEPARTMENT_BUDGET_TABLE = """
CREATE TABLE IF NOT EXISTS department_budget (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    department       TEXT    NOT NULL,
    fiscal_year      INTEGER NOT NULL,
    allocated_amount REAL    NOT NULL,
    notes            TEXT,
    UNIQUE(department, fiscal_year)
);
"""

# ── chat_messages ─────────────────────────────────────────────────────────────
CREATE_CHAT_MESSAGES_TABLE = """
CREATE TABLE IF NOT EXISTS chat_messages (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER NOT NULL REFERENCES users(id),
    role          TEXT    NOT NULL CHECK(role IN ('user', 'assistant')),
    content       TEXT    NOT NULL,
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
    "CREATE INDEX IF NOT EXISTS idx_chat_user         ON chat_messages(user_id);",
    "CREATE INDEX IF NOT EXISTS idx_payroll_month     ON payroll_records(month);",
    "CREATE INDEX IF NOT EXISTS idx_payroll_employee  ON payroll_records(employee_id);",
]

# ── all DDL in order ──────────────────────────────────────────────────────────
ALL_TABLES = [
    CREATE_USERS_TABLE,
    CREATE_LEAVE_REQUESTS_TABLE,
    CREATE_NOTIFICATIONS_TABLE,
    CREATE_USER_CREDENTIALS_TABLE,
    CREATE_SALARY_CONFIG_TABLE,
    CREATE_PAYROLL_RECORDS_TABLE,
    CREATE_DEPARTMENT_BUDGET_TABLE,
    CREATE_CHAT_MESSAGES_TABLE,
]

# ── valid values (shared across DB layer + UI) ────────────────────────────────
ROLES        = ["DBA", "HR", "Finance", "IT", "Other"]
DEPARTMENTS  = ["Engineering", "HR", "Finance", "IT", "Admin", "Other"]
LEAVE_TYPES  = ["Casual", "Sick", "Annual", "Emergency", "Other"]
LEAVE_STATUS = ["PENDING", "APPROVED", "REJECTED"]
