"""
Seed script — employees, salaries, budgets, and sample payroll.

Run once from the project root:
    python scripts/seed_finance_data.py

Idempotent: skips entries that already exist.

Author: Hassam Kafeel
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.db.database import db
from src.utils.logger import get_logger

logger = get_logger("seed")

# ──────────────────────────────────────────────────────────────────────────────
# EMPLOYEES TO SEED
# pin format kept consistent: 01-100-XXX for new employees
# ──────────────────────────────────────────────────────────────────────────────

EMPLOYEES = [
    # (full_name, pin, password, role, designation, department)
    ("Tariq Mahmood",  "01-100-001", "Tariq@123",  "Other",   "Chief Executive Officer",  "Admin"),
    ("Nadia Hussain",  "01-100-002", "Nadia@123",  "HR",      "HR Manager",               "HR"),
    ("Bilal Ahmed",    "01-100-003", "Bilal@123",  "HR",      "HR Associate",             "HR"),
    ("Zara Khan",      "01-100-004", "Zara@123",   "Finance", "Finance Manager",          "Finance"),
    ("Usman Farooq",   "01-100-005", "Usman@123",  "Finance", "Finance Associate",        "Finance"),
    ("Kamran Iqbal",   "01-100-006", "Kamran@123", "IT",      "IT Manager",               "IT"),
    ("Sana Malik",     "01-100-007", "Sana@123",   "Other",   "Senior Engineer",          "Engineering"),
    ("Asad Raza",      "01-100-008", "Asad@123",   "Other",   "Software Engineer",        "Engineering"),
    ("Faisal Sheikh",  "01-100-009", "Faisal@123", "Other",   "Junior Engineer",          "Engineering"),
]

# ──────────────────────────────────────────────────────────────────────────────
# SALARY CONFIG  (basic, allowances, deductions)
# keyed by PIN
# ──────────────────────────────────────────────────────────────────────────────

SALARIES: dict[str, tuple] = {
    # existing employees
    "01-249232-009": (90_000,  25_000,  8_000),   # Hassam Kafeel  (DBA)
    "01-249232-008": (85_000,  23_000,  8_000),   # Umair Khan     (Data Analyst)
    # new employees
    "01-100-001":    (250_000, 75_000, 30_000),   # Tariq Mahmood  (CEO)
    "01-100-002":    (120_000, 35_000, 12_000),   # Nadia Hussain  (HR Mgr)
    "01-100-003":    (65_000,  18_000,  6_000),   # Bilal Ahmed    (HR Assoc)
    "01-100-004":    (130_000, 38_000, 13_000),   # Zara Khan      (Finance Mgr)
    "01-100-005":    (70_000,  20_000,  7_000),   # Usman Farooq   (Finance Assoc)
    "01-100-006":    (110_000, 30_000, 10_000),   # Kamran Iqbal   (IT Mgr)
    "01-100-007":    (100_000, 28_000,  9_000),   # Sana Malik     (Sr. Engineer)
    "01-100-008":    (80_000,  22_000,  7_500),   # Asad Raza      (SW Engineer)
    "01-100-009":    (55_000,  15_000,  5_000),   # Faisal Sheikh  (Jr. Engineer)
}

# ──────────────────────────────────────────────────────────────────────────────
# DEPARTMENT BUDGETS  (department, fiscal_year, allocated)
# ──────────────────────────────────────────────────────────────────────────────

BUDGETS = [
    ("Engineering", 2026, 18_00_000, "Annual engineering headcount + project costs"),
    ("HR",          2026, 12_00_000, "HR operations, recruitment drives, training"),
    ("Finance",     2026, 10_00_000, "Finance department operations and audits"),
    ("IT",          2026,  8_00_000, "IT infrastructure, software licences"),
    ("Admin",       2026,  5_00_000, "Administrative and executive operations"),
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

    for full_name, pin, password, role, designation, department in EMPLOYEES:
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
        )
        pin_to_id[pin] = uid
        logger.info(f"  CREATED: {full_name} | {role} | {designation} | pin={pin}")

    # ensure Hassam's credential is stored
    if dba:
        existing_cred = db.get_credential(dba["id"])
        if not existing_cred:
            db.store_credential(dba["id"], "Hassam@1")
            logger.info("  Stored credential for Hassam Kafeel")

    # store Umair's credential if missing
    umair = db.get_user_by_pin("01-249232-008")
    if umair:
        existing_cred = db.get_credential(umair["id"])
        if not existing_cred:
            db.store_credential(umair["id"], "Umair@123")
            logger.info("  Stored credential for Umair Khan (default)")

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

    for month in ("2026-01", "2026-02"):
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
    print("\n── Seeding employees ─────────────────────────────────────────")
    pin_to_id = seed_employees()

    print("\n── Seeding salary configurations ────────────────────────────")
    seed_salaries(pin_to_id)

    print("\n── Seeding department budgets ────────────────────────────────")
    seed_budgets()

    print("\n── Seeding historical payroll (Jan + Feb 2026) ───────────────")
    seed_sample_payroll()

    print("\n✅  Seed complete.\n")
    print("Credentials summary (for DBA reference):")
    print("─" * 45)
    for user in db.get_all_users():
        cred = db.get_credential(user["id"]) or "—"
        print(f"  {user['full_name']:<22} PIN: {user['pin']:<15} PW: {cred}")
    print()
