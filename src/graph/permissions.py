"""
Intent Registry — single source of truth for the entire system.

Every intent, its allowed roles, and its required/optional slots are
defined here. Adding a new module = add intents here + add a node in
main_graph.py. Nothing else changes.

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
"""

from __future__ import annotations
from enum import Enum


# ══════════════════════════════════════════════════════════════════════════════
# INTENT ENUM
# ══════════════════════════════════════════════════════════════════════════════

class Intent(str, Enum):

    # ── Leave Management (all roles) ──────────────────────────────────────────
    LEAVE_SUBMIT          = "LEAVE_SUBMIT"           # submit a new leave request
    LEAVE_VIEW_OWN        = "LEAVE_VIEW_OWN"         # see own leave history/status
    LEAVE_VIEW_ALL        = "LEAVE_VIEW_ALL"         # HR/DBA: see all employee leaves
    LEAVE_VIEW_EMPLOYEE   = "LEAVE_VIEW_EMPLOYEE"    # HR/DBA: specific employee history
    LEAVE_CANCEL          = "LEAVE_CANCEL"           # employee: cancel own PENDING leave
    LEAVE_APPROVE         = "LEAVE_APPROVE"          # HR/DBA: approve a leave request
    LEAVE_REJECT          = "LEAVE_REJECT"           # HR/DBA: reject a leave request

    # ── HR Recruitment Pipeline (HR only) ─────────────────────────────────────
    HR_EXTRACT_RESUME     = "HR_EXTRACT_RESUME"      # extract structured data from resume(s)
    HR_SCORE_WITH_JD      = "HR_SCORE_WITH_JD"       # score resumes against a JD
    HR_SCORE_WITHOUT_JD   = "HR_SCORE_WITHOUT_JD"    # general resume quality check
    HR_JD_WEIGHT_ASSIGN   = "HR_JD_WEIGHT_ASSIGN"    # assign importance weights to JD
    HR_RANK_RESUMES       = "HR_RANK_RESUMES"        # rank already-scored resumes
    HR_EXPLAIN_SCORE      = "HR_EXPLAIN_SCORE"       # explain why a candidate scored X
    HR_BIAS_CHECK         = "HR_BIAS_CHECK"          # detect bias in scoring results

    # ── Finance (Finance + DBA only) ─────────────────────────────────────────
    FINANCE_VIEW_SALARIES = "FINANCE_VIEW_SALARIES"  # show all employee salaries
    FINANCE_RUN_PAYROLL   = "FINANCE_RUN_PAYROLL"    # process monthly payroll
    FINANCE_INCREMENT     = "FINANCE_INCREMENT"      # give salary increment
    FINANCE_BUDGET_QUERY  = "FINANCE_BUDGET_QUERY"   # check department budget

    # ── Admin / DBA only ──────────────────────────────────────────────────────
    ADMIN_ADD_USER        = "ADMIN_ADD_USER"         # register a new employee
    ADMIN_VIEW_USERS      = "ADMIN_VIEW_USERS"       # list / search employees
    ADMIN_MANAGE_USER     = "ADMIN_MANAGE_USER"      # deactivate / reactivate

    # ── Project Management (DBA + HR) ─────────────────────────────────────────
    PROJECT_OVERVIEW      = "PROJECT_OVERVIEW"       # portfolio summary — all projects
    PROJECT_STATUS        = "PROJECT_STATUS"         # status of one project by ID
    PROJECT_TIMELINE      = "PROJECT_TIMELINE"       # Gantt / phase timeline
    PROJECT_MATERIAL      = "PROJECT_MATERIAL"       # PPC material status / shortages
    PROJECT_TEAM          = "PROJECT_TEAM"           # team leads and members
    PROJECT_QUERY         = "PROJECT_QUERY"          # freeform project question

    # ── HR Feedback / Correction (HR only) ───────────────────────────────────
    HR_CORRECT_WEIGHTS    = "HR_CORRECT_WEIGHTS"     # correct weights from last weight/scoring run
    HR_CORRECT_SCORES     = "HR_CORRECT_SCORES"      # correct candidate scores from last scoring run

    # ── General (everyone) ────────────────────────────────────────────────────
    GENERAL_QUERY         = "GENERAL_QUERY"          # greetings, help, freeform Q&A

    # ── Fallback ──────────────────────────────────────────────────────────────
    UNKNOWN               = "UNKNOWN"                # could not classify


# ══════════════════════════════════════════════════════════════════════════════
# ROLE → ALLOWED INTENTS
# ══════════════════════════════════════════════════════════════════════════════

PERMISSIONS: dict[Intent, set[str]] = {
    # Leave — everyone can submit and view their own
    Intent.LEAVE_SUBMIT:        {"DBA", "HR", "Finance", "IT", "Other"},
    Intent.LEAVE_VIEW_OWN:      {"DBA", "HR", "Finance", "IT", "Other"},
    Intent.LEAVE_VIEW_ALL:      {"DBA", "HR"},
    Intent.LEAVE_VIEW_EMPLOYEE: {"DBA", "HR"},
    Intent.LEAVE_CANCEL:        {"DBA", "HR", "Finance", "IT", "Other"},
    Intent.LEAVE_APPROVE:       {"DBA", "HR"},
    Intent.LEAVE_REJECT:        {"DBA", "HR"},

    # HR pipeline — HR only
    Intent.HR_EXTRACT_RESUME:   {"HR", "DBA"},
    Intent.HR_SCORE_WITH_JD:    {"HR", "DBA"},
    Intent.HR_SCORE_WITHOUT_JD: {"HR", "DBA"},
    Intent.HR_JD_WEIGHT_ASSIGN: {"HR", "DBA"},
    Intent.HR_RANK_RESUMES:     {"HR", "DBA"},
    Intent.HR_EXPLAIN_SCORE:    {"HR", "DBA"},
    Intent.HR_BIAS_CHECK:       {"HR", "DBA"},
    Intent.HR_CORRECT_WEIGHTS:  {"HR", "DBA"},
    Intent.HR_CORRECT_SCORES:   {"HR", "DBA"},

    # Finance — Finance role + DBA only
    Intent.FINANCE_VIEW_SALARIES: {"Finance", "DBA"},
    Intent.FINANCE_RUN_PAYROLL:   {"Finance", "DBA"},
    Intent.FINANCE_INCREMENT:     {"Finance", "DBA"},
    Intent.FINANCE_BUDGET_QUERY:  {"Finance", "DBA"},

    # Admin — DBA only
    Intent.ADMIN_ADD_USER:      {"DBA"},
    Intent.ADMIN_VIEW_USERS:    {"DBA"},
    Intent.ADMIN_MANAGE_USER:   {"DBA"},

    # Project Management — DBA + HR
    Intent.PROJECT_OVERVIEW:    {"DBA", "HR"},
    Intent.PROJECT_STATUS:      {"DBA", "HR"},
    Intent.PROJECT_TIMELINE:    {"DBA", "HR"},
    Intent.PROJECT_MATERIAL:    {"DBA", "HR"},
    Intent.PROJECT_TEAM:        {"DBA", "HR"},
    Intent.PROJECT_QUERY:       {"DBA", "HR"},

    # General & unknown — everyone
    Intent.GENERAL_QUERY:       {"DBA", "HR", "Finance", "IT", "Other"},
    Intent.UNKNOWN:             {"DBA", "HR", "Finance", "IT", "Other"},
}


def is_allowed(intent: Intent | str, role: str) -> bool:
    """Return True if `role` is permitted to execute `intent`."""
    try:
        key = Intent(intent) if isinstance(intent, str) else intent
    except ValueError:
        return False
    return role in PERMISSIONS.get(key, set())


# ══════════════════════════════════════════════════════════════════════════════
# SLOT SCHEMAS — required + optional inputs per intent
# ══════════════════════════════════════════════════════════════════════════════

# Each entry: { "required": [...], "optional": [...] }
# required  = must be filled before the agent executes
# optional  = nice to have, agent uses defaults if absent

SLOT_SCHEMAS: dict[Intent, dict] = {

    # ── Leave ─────────────────────────────────────────────────────────────────
    Intent.LEAVE_SUBMIT: {
        "required": ["from_date", "to_date", "leave_type"],
        "optional": ["reason"],
    },
    Intent.LEAVE_VIEW_OWN: {
        "required": [],
        "optional": ["status_filter"],   # e.g. "PENDING"
    },
    Intent.LEAVE_VIEW_ALL: {
        "required": [],
        "optional": ["status_filter", "department_filter"],
    },
    Intent.LEAVE_VIEW_EMPLOYEE: {
        "required": ["employee_name_or_pin"],
        "optional": ["status_filter"],
    },
    Intent.LEAVE_CANCEL: {
        "required": ["leave_id"],
        "optional": [],
    },
    Intent.LEAVE_APPROVE: {
        "required": ["leave_id"],
        "optional": ["comments"],
    },
    Intent.LEAVE_REJECT: {
        "required": ["leave_id"],
        "optional": ["comments"],
    },

    # ── HR Pipeline ───────────────────────────────────────────────────────────
    Intent.HR_EXTRACT_RESUME: {
        "required": ["resume_input_type"],
        # resume_input_type: "pdf_single" | "pdf_bulk" | "text"
        "optional": ["resume_files", "domain", "role_applied"],
    },
    Intent.HR_SCORE_WITH_JD: {
        "required": ["jd_input_type", "resume_input_type"],
        # jd_input_type  : "text" | "pdf_single" | "pdf_bulk"
        # resume_input_type: "pdf_single" | "pdf_bulk"
        "optional": ["jd_text", "jd_files", "resume_files"],
    },
    Intent.HR_SCORE_WITHOUT_JD: {
        "required": ["resume_input_type"],
        "optional": ["resume_files"],
    },
    Intent.HR_JD_WEIGHT_ASSIGN: {
        "required": ["jd_input_type"],
        "optional": ["jd_text", "jd_files"],
    },
    Intent.HR_RANK_RESUMES: {
        "required": [],
        "optional": ["session_id"],      # refers to a prior scoring session
    },
    Intent.HR_EXPLAIN_SCORE: {
        "required": ["candidate_name_or_id"],
        "optional": ["session_id"],
    },
    Intent.HR_BIAS_CHECK: {
        "required": [],
        "optional": ["session_id"],
    },
    Intent.HR_CORRECT_WEIGHTS: {
        "required": [],
        "optional": [],
    },
    Intent.HR_CORRECT_SCORES: {
        "required": [],
        "optional": ["candidate_name"],
    },

    # ── Project Management ────────────────────────────────────────────────────
    Intent.PROJECT_OVERVIEW: {"required": [], "optional": []},
    Intent.PROJECT_STATUS:   {"required": [], "optional": ["project_id"]},
    Intent.PROJECT_TIMELINE: {"required": [], "optional": ["project_id"]},
    Intent.PROJECT_MATERIAL: {"required": [], "optional": ["project_id"]},
    Intent.PROJECT_TEAM:     {"required": [], "optional": ["project_id"]},
    Intent.PROJECT_QUERY:    {"required": [], "optional": ["query"]},

    # ── Finance ───────────────────────────────────────────────────────────────
    Intent.FINANCE_VIEW_SALARIES: {
        "required": [],
        "optional": [],
    },
    Intent.FINANCE_RUN_PAYROLL: {
        "required": [],
        "optional": ["month"],    # YYYY-MM e.g. 2026-03 — defaults to current month if absent
    },
    Intent.FINANCE_INCREMENT: {
        "required": ["employee_name_or_pin", "increment_percent"],
        "optional": [],
    },
    Intent.FINANCE_BUDGET_QUERY: {
        "required": [],
        "optional": ["department"],
    },

    # ── Admin ─────────────────────────────────────────────────────────────────
    Intent.ADMIN_ADD_USER: {
        "required": [],
        "optional": [],   # handled via UI form, not chat
    },
    Intent.ADMIN_VIEW_USERS: {
        "required": [],
        "optional": ["role_filter", "search_query"],
    },
    Intent.ADMIN_MANAGE_USER: {
        "required": ["employee_name_or_pin", "action"],   # action: activate|deactivate
        "optional": [],
    },

    # ── General / Unknown ─────────────────────────────────────────────────────
    Intent.GENERAL_QUERY: {"required": [], "optional": []},
    Intent.UNKNOWN:       {"required": [], "optional": []},
}


# ══════════════════════════════════════════════════════════════════════════════
# FRIENDLY LABELS — for UI and messages
# ══════════════════════════════════════════════════════════════════════════════

INTENT_LABELS: dict[Intent, str] = {
    Intent.LEAVE_SUBMIT:          "Submit Leave Request",
    Intent.LEAVE_VIEW_OWN:        "View My Leaves",
    Intent.LEAVE_VIEW_ALL:        "View All Leaves",
    Intent.LEAVE_VIEW_EMPLOYEE:   "View Employee Leave History",
    Intent.LEAVE_CANCEL:          "Cancel Leave Request",
    Intent.LEAVE_APPROVE:         "Approve Leave Request",
    Intent.LEAVE_REJECT:          "Reject Leave Request",
    Intent.HR_EXTRACT_RESUME:     "Extract Resume Sections",
    Intent.HR_SCORE_WITH_JD:      "Score Resumes Against JD",
    Intent.HR_SCORE_WITHOUT_JD:   "General Resume Assessment",
    Intent.HR_JD_WEIGHT_ASSIGN:   "Assign JD Section Weights",
    Intent.HR_RANK_RESUMES:       "Rank Candidates",
    Intent.HR_EXPLAIN_SCORE:      "Explain Candidate Score",
    Intent.HR_BIAS_CHECK:         "Bias Detection Check",
    Intent.HR_CORRECT_WEIGHTS:    "Correct JD Weights",
    Intent.HR_CORRECT_SCORES:     "Correct Candidate Scores",
    Intent.PROJECT_OVERVIEW:        "Project Portfolio Overview",
    Intent.PROJECT_STATUS:          "Project Status Report",
    Intent.PROJECT_TIMELINE:        "Project Timeline / Gantt",
    Intent.PROJECT_MATERIAL:        "Project Material Status",
    Intent.PROJECT_TEAM:            "Project Team Information",
    Intent.PROJECT_QUERY:           "Project Management Query",
    Intent.FINANCE_VIEW_SALARIES: "View All Employee Salaries",
    Intent.FINANCE_RUN_PAYROLL:   "Run Monthly Payroll",
    Intent.FINANCE_INCREMENT:     "Give Salary Increment",
    Intent.FINANCE_BUDGET_QUERY:  "Department Budget Status",
    Intent.ADMIN_ADD_USER:        "Add New Employee",
    Intent.ADMIN_VIEW_USERS:      "View Employees",
    Intent.ADMIN_MANAGE_USER:     "Manage Employee Account",
    Intent.GENERAL_QUERY:         "General Query",
    Intent.UNKNOWN:               "Unknown Request",
}


# ══════════════════════════════════════════════════════════════════════════════
# MODULE GROUPS — for routing in main_graph.py
# ══════════════════════════════════════════════════════════════════════════════

MODULE_LEAVE    = {Intent.LEAVE_SUBMIT, Intent.LEAVE_VIEW_OWN,
                   Intent.LEAVE_VIEW_ALL, Intent.LEAVE_VIEW_EMPLOYEE,
                   Intent.LEAVE_CANCEL, Intent.LEAVE_APPROVE, Intent.LEAVE_REJECT}

MODULE_HR       = {Intent.HR_EXTRACT_RESUME,
                   Intent.HR_SCORE_WITH_JD, Intent.HR_SCORE_WITHOUT_JD,
                   Intent.HR_JD_WEIGHT_ASSIGN, Intent.HR_RANK_RESUMES,
                   Intent.HR_EXPLAIN_SCORE, Intent.HR_BIAS_CHECK,
                   Intent.HR_CORRECT_WEIGHTS, Intent.HR_CORRECT_SCORES}

MODULE_FINANCE  = {Intent.FINANCE_VIEW_SALARIES, Intent.FINANCE_RUN_PAYROLL,
                   Intent.FINANCE_INCREMENT, Intent.FINANCE_BUDGET_QUERY}

MODULE_PROJECT  = {Intent.PROJECT_OVERVIEW, Intent.PROJECT_STATUS,
                   Intent.PROJECT_TIMELINE, Intent.PROJECT_MATERIAL,
                   Intent.PROJECT_TEAM, Intent.PROJECT_QUERY}

MODULE_ADMIN    = {Intent.ADMIN_ADD_USER, Intent.ADMIN_VIEW_USERS,
                   Intent.ADMIN_MANAGE_USER}

MODULE_GENERAL  = {Intent.GENERAL_QUERY, Intent.UNKNOWN}
