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
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name         TEXT    NOT NULL,
    pin               TEXT    NOT NULL UNIQUE,          -- CNIC / employee ID, used as login
    password_hash     TEXT    NOT NULL,
    role              TEXT    NOT NULL CHECK(role IN ('DBA', 'HR', 'Finance', 'IT', 'Other')),
    designation       TEXT    NOT NULL,
    department        TEXT    NOT NULL CHECK(department IN
                          ('Engineering', 'HR', 'Finance', 'IT', 'Admin', 'Other')),
    employment_status TEXT    NOT NULL DEFAULT 'Permanent'
                          CHECK(employment_status IN
                          ('Probationary', 'Permanent', 'Contract', 'Intern')),
    is_active         INTEGER NOT NULL DEFAULT 1,
    created_by        INTEGER REFERENCES users(id),     -- NULL for seed DBA
    created_at        TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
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

# ── leave_balance (annual entitlement per employee) ──────────────────────────
# Balances are initialised on user creation based on LEAVE_ENTITLEMENTS policy.
# HR/DBA can manually adjust. Deducted on leave approval; restored on rejection.
CREATE_LEAVE_BALANCE_TABLE = """
CREATE TABLE IF NOT EXISTS leave_balance (
    employee_id   INTEGER PRIMARY KEY REFERENCES users(id),
    annual        INTEGER NOT NULL DEFAULT 0,
    casual        INTEGER NOT NULL DEFAULT 0,
    sick          INTEGER NOT NULL DEFAULT 0,
    emergency     INTEGER NOT NULL DEFAULT 0,
    other         INTEGER NOT NULL DEFAULT 0,
    updated_at    TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""

# ── weight_feedback (HR-corrected weight assignments — learning loop) ─────────
# When HR overrides the agent's weights for a JD, the correction is stored here
# and later written back to ChromaDB as a new few-shot with human_validated=True.
CREATE_WEIGHT_FEEDBACK_TABLE = """
CREATE TABLE IF NOT EXISTS weight_feedback (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    jd_text           TEXT    NOT NULL,
    jd_ref            TEXT,                           -- optional external reference / ID
    original_weights  TEXT    NOT NULL,               -- JSON {"basic_info": 1.0, ...}
    corrected_weights TEXT    NOT NULL,               -- JSON, must sum to 10.0
    corrected_by      INTEGER REFERENCES users(id),   -- HR/DBA user who corrected
    correction_notes  TEXT,                           -- free-text rationale
    embedded          INTEGER NOT NULL DEFAULT 0,     -- 1 once written to ChromaDB
    created_at        TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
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

# ── candidates (extracted resumes) ───────────────────────────────────────────
CREATE_CANDIDATES_TABLE = """
CREATE TABLE IF NOT EXISTS candidates (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name             TEXT    NOT NULL,
    email                 TEXT,
    phone                 TEXT,
    linkedin              TEXT,
    github                TEXT,
    source_file           TEXT    NOT NULL,
    domain                TEXT,
    role_applied          TEXT,
    extracted_json_path   TEXT    NOT NULL,
    completeness_score    REAL    NOT NULL DEFAULT 0.0,
    flags                 TEXT    NOT NULL DEFAULT '[]',   -- JSON array of anomaly strings
    extraction_timestamp  TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
    extracted_by          INTEGER REFERENCES users(id)
);
"""

# ── scoring_results (resume × JD scoring output) ─────────────────────────────
CREATE_SCORING_RESULTS_TABLE = """
CREATE TABLE IF NOT EXISTS scoring_results (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id        INTEGER REFERENCES candidates(id),
    candidate_name      TEXT    NOT NULL,
    jd_role             TEXT    NOT NULL,
    jd_text             TEXT,
    weights_json        TEXT    NOT NULL,               -- JSON {basic_info, skills, experience, education, self_evaluation}
    section_scores_json TEXT    NOT NULL,               -- JSON, each key <= its weight
    overall_score       REAL    NOT NULL,               -- sum of section_scores, max 10.0
    fit_level           TEXT    NOT NULL,               -- Excellent/Good/Moderate/Weak/Poor Fit
    strengths_json      TEXT    NOT NULL DEFAULT '[]',  -- JSON array of strength strings
    gaps_json           TEXT    NOT NULL DEFAULT '[]',  -- JSON array of gap strings
    university_tier     TEXT,                           -- tier_1 / tier_2 / tier_3 / unknown
    jd_match_source     TEXT,                           -- chromadb_retrieved / domain_default
    few_shot_used       INTEGER NOT NULL DEFAULT 0,     -- 1 if scoring_examples were found
    confidence          REAL,
    confidence_level    TEXT,
    reasoning           TEXT,                           -- LLM reasoning chain
    scored_by           INTEGER REFERENCES users(id),
    scored_at           TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
    hr_corrected        INTEGER NOT NULL DEFAULT 0,     -- 1 if HR provided correction
    correction_json     TEXT                            -- JSON of HR-corrected scores
);
"""

# ── scoring_feedback (HR corrections → fed back to ChromaDB) ─────────────────
CREATE_SCORING_FEEDBACK_TABLE = """
CREATE TABLE IF NOT EXISTS scoring_feedback (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    scoring_result_id   INTEGER NOT NULL REFERENCES scoring_results(id),
    original_scores     TEXT    NOT NULL,               -- JSON section scores before correction
    corrected_scores    TEXT    NOT NULL,               -- JSON section scores after HR correction
    corrected_by        INTEGER REFERENCES users(id),
    hr_comments         TEXT,
    embedded            INTEGER NOT NULL DEFAULT 0,     -- 1 once written to ChromaDB
    created_at          TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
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
    "CREATE INDEX IF NOT EXISTS idx_candidates_email      ON candidates(email);",
    "CREATE INDEX IF NOT EXISTS idx_candidates_domain     ON candidates(domain);",
    "CREATE INDEX IF NOT EXISTS idx_scoring_candidate     ON scoring_results(candidate_id);",
    "CREATE INDEX IF NOT EXISTS idx_scoring_fit           ON scoring_results(fit_level);",
    "CREATE INDEX IF NOT EXISTS idx_scoring_overall       ON scoring_results(overall_score);",
]

# ── all DDL in order ──────────────────────────────────────────────────────────
ALL_TABLES = [
    CREATE_USERS_TABLE,
    CREATE_LEAVE_REQUESTS_TABLE,
    CREATE_LEAVE_BALANCE_TABLE,
    CREATE_NOTIFICATIONS_TABLE,
    CREATE_USER_CREDENTIALS_TABLE,
    CREATE_SALARY_CONFIG_TABLE,
    CREATE_PAYROLL_RECORDS_TABLE,
    CREATE_DEPARTMENT_BUDGET_TABLE,
    CREATE_WEIGHT_FEEDBACK_TABLE,
    CREATE_CHAT_MESSAGES_TABLE,
    CREATE_CANDIDATES_TABLE,
    CREATE_SCORING_RESULTS_TABLE,
    CREATE_SCORING_FEEDBACK_TABLE,
]

# ── valid values (shared across DB layer + UI) ────────────────────────────────
ROLES              = ["DBA", "HR", "Finance", "IT", "Other"]
DEPARTMENTS        = ["Engineering", "HR", "Finance", "IT", "Admin", "Other"]
LEAVE_TYPES        = ["Casual", "Sick", "Annual", "Emergency", "Other"]
LEAVE_STATUS       = ["PENDING", "APPROVED", "REJECTED"]
EMPLOYMENT_STATUSES = ["Probationary", "Permanent", "Contract", "Intern"]

# ── leave policy: annual entitlement (days) per employment_status ─────────────
# Probationary employees may not take Annual leave.
# "Other" type is always 0 — discretionary, granted manually by HR.
LEAVE_ENTITLEMENTS: dict[str, dict[str, int]] = {
    "Permanent":    {"Annual": 15, "Casual": 7, "Sick": 10, "Emergency": 3, "Other": 0},
    "Contract":     {"Annual": 10, "Casual": 5, "Sick":  7, "Emergency": 2, "Other": 0},
    "Probationary": {"Annual":  0, "Casual": 5, "Sick":  7, "Emergency": 2, "Other": 0},
    "Intern":       {"Annual":  0, "Casual": 3, "Sick":  5, "Emergency": 1, "Other": 0},
}

# ── leave policy: submission rules ───────────────────────────────────────────
LEAVE_POLICY = {
    "min_notice_days": {          # minimum working days notice before leave start
        "Annual":    2,
        "Casual":    1,
        "Sick":      0,           # no notice required for sick leave
        "Emergency": 0,
        "Other":     1,
    },
    "max_consecutive_days": {     # max continuous days per single request
        "Annual":    15,
        "Casual":    3,
        "Sick":      7,
        "Emergency": 3,
        "Other":     5,
    },
    "probationary_blocked": ["Annual"],   # leave types blocked during probation
}
