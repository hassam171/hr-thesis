"""
Seed script — employees, salaries, budgets, and sample payroll.

Run once from the project root:
    python scripts/seed_finance_data.py

Idempotent: skips entries that already exist.

Author: Hassam Kafeel
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.db.database import db
from src.utils.logger import get_logger

logger = get_logger("seed")

# ──────────────────────────────────────────────────────────────────────────────
# EMPLOYEES TO SEED
# pin format kept consistent: 01-100-XXX for new employees
# ──────────────────────────────────────────────────────────────────────────────

EMPLOYEES = [
    # (full_name, pin, password, role, designation, department, employment_status)
    # ── original employees ─────────────────────────────────────────────────────
    ("Tariq Mahmood",  "01-249232-001", "Tariq@123",  "Other",   "Chief Executive Officer",   "Admin",       "Permanent"),
    ("Nadia Hussain",  "01-249232-002", "Nadia@123",  "HR",      "HR Manager",                "HR",          "Permanent"),
    ("Bilal Ahmed",    "01-249232-003", "Bilal@123",  "HR",      "HR Associate",              "HR",          "Permanent"),
    ("Zara Khan",      "01-249232-004", "Zara@123",   "Finance", "Finance Manager",           "Finance",     "Permanent"),
    ("Usman Farooq",   "01-249232-005", "Usman@123",  "Finance", "Finance Associate",         "Finance",     "Permanent"),
    ("Kamran Iqbal",   "01-249232-006", "Kamran@123", "IT",      "IT Manager",                "IT",          "Permanent"),
    ("Sana Malik",     "01-249232-007", "Sana@123",   "Other",   "Senior Engineer",           "Engineering", "Permanent"),
    ("Asad Raza",      "01-249232-010", "Asad@123",   "Other",   "Software Engineer",         "Engineering", "Permanent"),
    ("Faisal Sheikh",  "01-249232-011", "Faisal@123", "Other",   "Junior Engineer",           "Engineering", "Permanent"),
    # ── new employees (012–025) ────────────────────────────────────────────────
    ("Waqar Ahmed",    "01-249232-012", "Waqar@123",  "Other",   "Lead Engineer",             "Engineering", "Permanent"),
    ("Omar Shaikh",    "01-249232-013", "Omar@123",   "Other",   "Senior Software Engineer",  "Engineering", "Permanent"),
    ("Rizwan Butt",    "01-249232-014", "Rizwan@123", "Other",   "DevOps Engineer",           "Engineering", "Permanent"),
    ("Sadia Parveen",  "01-249232-015", "Sadia@123",  "Other",   "QA Engineer",               "Engineering", "Probationary"),
    ("Junaid Ali",     "01-249232-016", "Junaid@123", "Other",   "Software Engineer",         "Engineering", "Contract"),
    ("Rabia Noor",     "01-249232-017", "Rabia@123",  "IT",      "Data Analyst",              "IT",          "Permanent"),
    ("Saad Zafar",     "01-249232-018", "Saad@123",   "IT",      "IT Support Engineer",       "IT",          "Permanent"),
    ("Talha Nawaz",    "01-249232-019", "Talha@123",  "IT",      "Network Engineer",          "IT",          "Contract"),
    ("Hira Baig",      "01-249232-020", "Hira@123",   "HR",      "HR Specialist",             "HR",          "Contract"),
    ("Nimra Javed",    "01-249232-021", "Nimra@123",  "HR",      "Recruitment Specialist",    "HR",          "Permanent"),
    ("Maham Tariq",    "01-249232-022", "Maham@123",  "Finance", "Accounts Officer",          "Finance",     "Permanent"),
    ("Hassan Mirza",   "01-249232-023", "Hassan@123", "Finance", "Junior Finance Analyst",    "Finance",     "Contract"),
    ("Amna Siddiqui",  "01-249232-024", "Amna@123",   "Other",   "Executive Assistant",       "Admin",       "Permanent"),
    ("Ayesha Qureshi", "01-249232-025", "Ayesha@123", "Other",   "Admin Officer",             "Admin",       "Contract"),
]

# ──────────────────────────────────────────────────────────────────────────────
# SALARY CONFIG  (basic, allowances, deductions)
# keyed by PIN
# ──────────────────────────────────────────────────────────────────────────────

SALARIES: dict[str, tuple] = {
    # (basic, allowances, deductions)
    # ── pre-existing / special accounts ───────────────────────────────────────
    "01-249232-009": ( 90_000, 25_000,  8_000),   # Hassam Kafeel      (DBA)
    "01-249232-008": ( 85_000, 23_000,  8_000),   # Umair Khan         (Data Analyst)
    # ── original seeded employees ─────────────────────────────────────────────
    "01-249232-001": (250_000, 75_000, 30_000),   # Tariq Mahmood      (CEO)
    "01-249232-002": (120_000, 35_000, 12_000),   # Nadia Hussain      (HR Mgr)
    "01-249232-003": ( 65_000, 18_000,  6_000),   # Bilal Ahmed        (HR Assoc)
    "01-249232-004": (130_000, 38_000, 13_000),   # Zara Khan          (Finance Mgr)
    "01-249232-005": ( 70_000, 20_000,  7_000),   # Usman Farooq       (Finance Assoc)
    "01-249232-006": (110_000, 30_000, 10_000),   # Kamran Iqbal       (IT Mgr)
    "01-249232-007": (100_000, 28_000,  9_000),   # Sana Malik         (Sr. Engineer)
    "01-249232-010": ( 80_000, 22_000,  7_500),   # Asad Raza          (SW Engineer)
    "01-249232-011": ( 55_000, 15_000,  5_000),   # Faisal Sheikh      (Jr. Engineer)
    # ── new employees ─────────────────────────────────────────────────────────
    "01-249232-012": (145_000, 42_000, 14_000),   # Waqar Ahmed        (Lead Engineer)
    "01-249232-013": (105_000, 30_000, 10_000),   # Omar Shaikh        (Sr. SW Engineer)
    "01-249232-014": ( 95_000, 27_000,  9_000),   # Rizwan Butt        (DevOps Engineer)
    "01-249232-015": ( 52_000, 14_000,  5_000),   # Sadia Parveen      (QA - Probationary)
    "01-249232-016": ( 78_000, 21_000,  7_500),   # Junaid Ali         (SW Engineer - Contract)
    "01-249232-017": ( 88_000, 24_000,  8_500),   # Rabia Noor         (Data Analyst)
    "01-249232-018": ( 68_000, 19_000,  6_500),   # Saad Zafar         (IT Support)
    "01-249232-019": ( 82_000, 23_000,  8_000),   # Talha Nawaz        (Network Eng - Contract)
    "01-249232-020": ( 72_000, 20_000,  7_000),   # Hira Baig          (HR Specialist - Contract)
    "01-249232-021": ( 70_000, 19_000,  6_500),   # Nimra Javed        (Recruitment Specialist)
    "01-249232-022": ( 78_000, 22_000,  7_500),   # Maham Tariq        (Accounts Officer)
    "01-249232-023": ( 58_000, 16_000,  5_500),   # Hassan Mirza       (Jr. Finance Analyst - Contract)
    "01-249232-024": ( 55_000, 15_000,  5_000),   # Amna Siddiqui      (Executive Assistant)
    "01-249232-025": ( 52_000, 14_000,  5_000),   # Ayesha Qureshi     (Admin Officer - Contract)
}

# ──────────────────────────────────────────────────────────────────────────────
# DEPARTMENT BUDGETS  (department, fiscal_year, allocated)
# ──────────────────────────────────────────────────────────────────────────────

BUDGETS = [
    ("Engineering", 2026, 32_00_000, "Annual engineering headcount + project costs"),
    ("HR",          2026, 15_00_000, "HR operations, recruitment drives, training"),
    ("Finance",     2026, 13_00_000, "Finance department operations and audits"),
    ("IT",          2026, 12_00_000, "IT infrastructure, software licences, headcount"),
    ("Admin",       2026,  7_00_000, "Administrative and executive operations"),
]

# ──────────────────────────────────────────────────────────────────────────────
# SEED HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def seed_employees() -> dict[str, int]:
    """Create employees. Returns {pin: user_id}."""
    # get DBA id for created_by
    dba = db.get_user_by_pin("01-249232-009")
    dba_id = dba["id"] if dba else None

    pin_to_id: dict[str, int] = {}

    # record existing users
    for user in db.get_all_users():
        pin_to_id[user["pin"]] = user["id"]

    for full_name, pin, password, role, designation, department, employment_status in EMPLOYEES:
        if db.get_user_by_pin(pin):
            logger.info(f"  SKIP (exists): {full_name} ({pin})")
            continue
        uid = db.create_user(
            full_name=full_name,
            pin=pin,
            password=password,
            role=role,
            designation=designation,
            department=department,
            created_by=dba_id,
            plain_password=password,
            employment_status=employment_status,
        )
        pin_to_id[pin] = uid
        logger.info(f"  CREATED: {full_name} | {role} | {designation} | pin={pin}")

    # ensure Hassam's credential is stored
    if dba:
        existing_cred = db.get_credential(dba["id"])
        if not existing_cred:
            db.store_credential(dba["id"], "Hassam@1")
            logger.info("  Stored credential for Hassam Kafeel")

    # store Umair's credential if missing (real password is Osama@1)
    umair = db.get_user_by_pin("01-249232-008")
    if umair:
        existing_cred = db.get_credential(umair["id"])
        if not existing_cred:
            db.store_credential(umair["id"], "Osama@1")
            logger.info("  Stored credential for Umair Khan")

    return pin_to_id


def seed_salaries(pin_to_id: dict[str, int]) -> None:
    """Upsert salary configurations for all employees."""
    for pin, (basic, allowances, deductions) in SALARIES.items():
        user = db.get_user_by_pin(pin)
        if not user:
            logger.warning(f"  SKIP salary (user not found): pin={pin}")
            continue
        db.upsert_salary_config(user["id"], basic, allowances, deductions)
        logger.info(
            f"  SALARY: {user['full_name']} | "
            f"basic={basic:,} allowances={allowances:,} deductions={deductions:,} "
            f"net={(basic+allowances-deductions):,}"
        )


def seed_budgets() -> None:
    """Upsert department budgets."""
    for department, year, allocated, notes in BUDGETS:
        db.upsert_budget(department, year, allocated, notes)
        logger.info(f"  BUDGET: {department} {year} — Rs {allocated:,}")


def seed_sample_payroll() -> None:
    """Seed two months of historical payroll (Jan + Feb 2026) if not already done."""
    dba = db.get_user_by_pin("01-249232-009")
    dba_id = dba["id"] if dba else 1

    for month in ("2026-01", "2026-02", "2026-03"):
        if db.is_payroll_processed(month):
            logger.info(f"  SKIP payroll (already exists): {month}")
            continue
        records = db.run_payroll(month, processed_by=dba_id)
        total = sum(r["net_salary"] for r in records)
        logger.info(f"  PAYROLL: {month} — {len(records)} employees | net total Rs {total:,}")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\nSeeding employees...")
    pin_to_id = seed_employees()

    print("\nSeeding salary configurations...")
    seed_salaries(pin_to_id)

    print("\nSeeding department budgets...")
    seed_budgets()

    print("\nSeeding historical payroll (Jan + Feb + Mar 2026)...")
    seed_sample_payroll()

    print("\nSeed complete.\n")
    print("Credentials summary (for DBA reference):")
    print("-" * 60)
    for user in db.get_all_users():
        cred = db.get_credential(user["id"]) or "N/A"
        print(f"  {user['full_name']:<22} PIN: {user['pin']:<15} PW: {cred}")
    print()
