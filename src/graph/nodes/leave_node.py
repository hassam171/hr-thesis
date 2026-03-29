"""
Leave node — handles all leave-related intents:
  LEAVE_SUBMIT / LEAVE_VIEW_OWN / LEAVE_VIEW_ALL / LEAVE_VIEW_EMPLOYEE
"""
from __future__ import annotations

from src.db.database import db
from src.graph.permissions import Intent
from src.graph.state import AgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run(state: AgentState) -> AgentState:
    intent = state.get("intent")
    slots  = state.get("slots", {})
    uid    = state["user_id"]

    try:
        if intent == Intent.LEAVE_SUBMIT:
            response = _submit(uid, slots)
        elif intent == Intent.LEAVE_VIEW_OWN:
            response = _view_own(uid, slots)
        elif intent == Intent.LEAVE_VIEW_ALL:
            response = _view_all(slots)
        elif intent == Intent.LEAVE_VIEW_EMPLOYEE:
            response = _view_employee(slots)
        else:
            response = "I could not process that leave request. Please try again."
    except Exception as exc:
        logger.error(f"leave_node error: {exc}")
        response = f"An error occurred: {exc}"

    return {**state, "response": response}


# ── handlers ──────────────────────────────────────────────────────────────────

def _submit(user_id: int, slots: dict) -> str:
    leave_id = db.submit_leave(
        employee_id=user_id,
        leave_type=slots["leave_type"],
        from_date=slots["from_date"],
        to_date=slots["to_date"],
        reason=slots.get("reason", ""),
    )
    return (
        f"Your **{slots['leave_type']}** leave request has been submitted.\n\n"
        f"- **From:** {slots['from_date']}\n"
        f"- **To:** {slots['to_date']}\n"
        f"- **Reason:** {slots.get('reason') or '—'}\n"
        f"- **Request ID:** #{leave_id}\n\n"
        f"HR has been notified and will review your request."
    )


def _view_own(user_id: int, slots: dict) -> str:
    leaves = db.get_leaves_by_employee(user_id)
    if not leaves:
        return "You have no leave requests on record."

    status_f = slots.get("status_filter", "").upper()
    if status_f in ("PENDING", "APPROVED", "REJECTED"):
        leaves = [l for l in leaves if l["status"] == status_f]

    if not leaves:
        return f"You have no **{status_f}** leave requests."

    lines = [f"**Your leave requests ({len(leaves)}):**\n"]
    for l in leaves[:10]:   # cap at 10 in chat
        lines.append(
            f"- #{l['id']} · {l['leave_type']} · "
            f"{l['from_date']} → {l['to_date']} · **{l['status']}**"
            + (f" _(HR: {l['hr_comments']})_" if l.get("hr_comments") else "")
        )
    if len(leaves) > 10:
        lines.append(f"\n_…and {len(leaves)-10} more. See **My Leaves** page for full history._")
    return "\n".join(lines)


def _view_all(slots: dict) -> str:
    status_f = slots.get("status_filter", "").upper()
    leaves   = db.get_all_leaves()

    if status_f in ("PENDING", "APPROVED", "REJECTED"):
        leaves = [l for l in leaves if l["status"] == status_f]

    if not leaves:
        label = f" **{status_f}**" if status_f else ""
        return f"No{label} leave requests found."

    pending  = sum(1 for l in leaves if l["status"] == "PENDING")
    approved = sum(1 for l in leaves if l["status"] == "APPROVED")
    rejected = sum(1 for l in leaves if l["status"] == "REJECTED")

    lines = [
        f"**Leave requests: {len(leaves)} total** "
        f"({pending} pending · {approved} approved · {rejected} rejected)\n"
    ]
    for l in leaves[:8]:
        lines.append(
            f"- **{l.get('employee_name','?')}** · {l['leave_type']} · "
            f"{l['from_date']} → {l['to_date']} · **{l['status']}**"
        )
    if len(leaves) > 8:
        lines.append(f"\n_…and {len(leaves)-8} more. See **Leave Requests** dashboard._")
    return "\n".join(lines)


def _view_employee(slots: dict) -> str:
    query = slots.get("employee_name_or_pin", "").strip()
    users = db.get_all_users()

    # match by name (partial) or exact pin
    matches = [
        u for u in users
        if query.lower() in u["full_name"].lower()
        or query == u["pin"]
    ]

    if not matches:
        return f"No employee found matching **'{query}'**."

    if len(matches) > 1:
        names = ", ".join(u["full_name"] for u in matches[:5])
        return (
            f"Multiple employees match **'{query}'**: {names}.\n"
            f"Please be more specific or use the employee's PIN."
        )

    emp    = matches[0]
    leaves = db.get_leaves_by_employee(emp["id"])

    status_f = slots.get("status_filter", "").upper()
    if status_f in ("PENDING", "APPROVED", "REJECTED"):
        leaves = [l for l in leaves if l["status"] == status_f]

    if not leaves:
        return f"**{emp['full_name']}** has no leave requests on record."

    lines = [f"**{emp['full_name']}'s leave history ({len(leaves)}):**\n"]
    for l in leaves[:8]:
        lines.append(
            f"- #{l['id']} · {l['leave_type']} · "
            f"{l['from_date']} → {l['to_date']} · **{l['status']}**"
        )
    return "\n".join(lines)
