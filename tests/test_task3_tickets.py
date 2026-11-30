"""End-to-end automated tests for Task 3: Structured Tickets, Routing, SLA & Handoff."""

from __future__ import annotations

import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.security import ActorContext, UnauthorizedError  # noqa: E402
from src.ticket_workflow import TicketWorkflowManager, calculate_business_minutes  # noqa: E402

ADMIN = ActorContext(user_id="admin_1", role="admin")
CUSTOMER = ActorContext(user_id="cust_1", role="customer")


def _make_manager(tmp_path: Path, now_dt: datetime) -> TicketWorkflowManager:
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT_DIR / "config" / "pipeline_config.yaml", tmp_path / "config" / "pipeline_config.yaml")
    return TicketWorkflowManager(project_root=tmp_path, now_fn=lambda: now_dt)


def test_missing_mandatory_fields_requested_and_extracted_on_followup(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)  # Tuesday business hours
    mgr = _make_manager(tmp_path, t0)

    incomplete = mgr.create_tickets_from_conversation(
        "My payment failed and I need a refund for Python course",
        now=t0,
    )
    assert incomplete.status == "needs_missing_info"
    assert set(incomplete.missing_fields) == {"customer_name", "contact_details", "order_id"}

    complete = mgr.create_tickets_from_conversation(
        [
            "My payment failed and I need a refund for Python course.",
            "My name is Eswar Chandra, email eswar.student@gmail.com, order ORD-4821 for INR 1499.00.",
        ],
        now=t0,
    )
    assert complete.status == "assigned"
    assert len(complete.tickets) == 1
    t = complete.tickets[0]
    assert t["customer_name"] == "Eswar Chandra"
    assert "ORD-4821" in t["order_ids"]
    assert "Python" in t["products"]
    assert t["assigned_agent_id"] == "agent_billing"


def test_priority_scoring_skill_workload_and_unavailable_team_routing(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    mgr = _make_manager(tmp_path, t0)

    # Low vs Critical priority scoring
    p_low, s_low, _ = mgr.calculate_priority(
        issue_text="Small question about syllabus order",
        waiting_minutes=2,
        customer_impact="low",
    )
    p_crit, s_crit, breakdown = mgr.calculate_priority(
        issue_text="Urgent double charge and unauthorized account compromise ASAP",
        waiting_minutes=60,
        customer_impact="enterprise",
    )
    assert p_low in {"P3", "P4"}
    assert p_crit == "P1" and s_crit > s_low
    assert breakdown["severity"] == "critical"

    # Make specialized & general teams unavailable/at capacity -> queued_unavailable_team
    for ag in mgr.list_agents():
        mgr.set_agent_availability(ag["agent_id"], available=False)

    unavail = mgr.create_tickets_from_conversation(
        "My name is Priya Nair, email priya@example.com. My Power BI dashboard shows ERR-502.",
        now=t0,
    )
    assert unavail.status == "queued_unavailable_team"
    assert unavail.tickets[0]["routing_queue"] == "unavailable_team_fallback"
    assert unavail.tickets[0]["assigned_agent_id"] is None


def test_after_hours_and_oncall_routing(tmp_path: Path) -> None:
    t_after = datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc)  # 22:30 UTC outside 09:00-18:00
    mgr = _make_manager(tmp_path, t_after)

    normal = mgr.create_tickets_from_conversation(
        "My name is Ravi Kumar, phone +91 98765 43210. I have a question about certificate access in Excel course.",
        now=t_after,
    )
    assert normal.status == "queued_after_hours"
    assert normal.tickets[0]["routing_queue"] == "after_hours_next_business_day"

    urgent_p1 = mgr.create_tickets_from_conversation(
        "My name is Anita Rao, email anita@example.com. Urgent unauthorized account compromise and double charge on ORD-7712 for Python!",
        waiting_minutes=45,
        customer_impact="enterprise",
        now=t_after,
    )
    assert urgent_p1.tickets[0]["priority"] == "P1"
    assert urgent_p1.status == "assigned"
    assert urgent_p1.tickets[0]["routing_queue"] == "on_call_queue"
    assert urgent_p1.tickets[0]["assigned_agent_id"] == "agent_oncall"


def test_sla_excludes_weekends_holidays_warns_75_and_escalates_breach(tmp_path: Path) -> None:
    # Friday 2026-11-27 17:30 UTC (30 min left in business day)
    t_fri = datetime(2026, 11, 27, 17, 30, tzinfo=timezone.utc)
    mgr = _make_manager(tmp_path, t_fri)

    # Configure Monday 2026-11-30 as holiday in addition to Sat/Sun weekend
    mgr.update_sla_rules({"holidays": ["2026-11-30"]}, actor=ADMIN, now=t_fri)

    created = mgr.create_tickets_from_conversation(
        "My name is Kiran Das, email kiran@example.com. I am blocked and failed to access Power BI module with ERR-500.",
        waiting_minutes=30,
        customer_impact="blocked_deadline",
        explicit_severity="high",
        explicit_sentiment="negative",
        now=t_fri,
    )
    t_id = created.tickets[0]["ticket_id"]
    assert created.tickets[0]["priority"] == "P2"  # 240 business min SLA

    # By Monday 12:00 UTC (holiday + after Sat/Sun weekend), only 30 business minutes elapsed
    rules = mgr.get_sla_rules()
    mon_noon = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    assert calculate_business_minutes(t_fri, mon_noon, rules) == 30.0

    # Tuesday 11:30 UTC -> 30 (Fri) + 150 (Tue 09:00-11:30) = 180 min = 75% of 240 -> warning_75
    tue_warn = datetime(2026, 12, 1, 11, 30, tzinfo=timezone.utc)
    eval_warn = mgr.evaluate_open_tickets_sla(now=tue_warn)
    rec_warn = next(x for x in eval_warn if x["ticket_id"] == t_id)
    assert rec_warn["elapsed_business_min"] == 180.0
    assert rec_warn["sla_status"] == "warning_75"
    assert rec_warn["escalated"] is False

    # Tuesday 12:30 UTC -> 240 min = 100% -> breached & auto-escalated
    tue_breach = datetime(2026, 12, 1, 12, 30, tzinfo=timezone.utc)
    eval_breach = mgr.evaluate_open_tickets_sla(now=tue_breach)
    rec_breach = next(x for x in eval_breach if x["ticket_id"] == t_id)
    assert rec_breach["sla_status"] == "breached"
    assert rec_breach["escalated"] is True


def test_runtime_sla_changes_recalculate_open_tickets_and_enforce_rbac(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
    mgr = _make_manager(tmp_path, t0)

    res = mgr.create_tickets_from_conversation(
        "My name is Sam Lee, email sam@example.com. Question about Power BI dataset formatting.",
        explicit_severity="medium",
        explicit_sentiment="neutral",
        now=t0,
    )
    assert res.tickets[0]["priority"] == "P3"  # default 480 min SLA

    # Unauthorized customer cannot change runtime SLA
    with pytest.raises(UnauthorizedError):
        mgr.update_sla_rules({"priority_sla_minutes": {"P3": 60}}, actor=CUSTOMER, now=t0)

    # At 11:00 UTC (120 min elapsed), admin tightens P3 SLA to 100 minutes at runtime -> immediate breach
    t_later = datetime(2026, 12, 1, 11, 0, tzinfo=timezone.utc)
    mgr.update_sla_rules({"priority_sla_minutes": {"P3": 100}}, actor=ADMIN, now=t_later)
    tickets = mgr.list_tickets()
    assert tickets[0]["sla_allowed_minutes"] == 100
    assert tickets[0]["sla_status"] == "breached"
    assert tickets[0]["escalated"] is True


def test_duplicate_detection_grouping_separation_and_masked_handoff(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    mgr = _make_manager(tmp_path, t0)

    # Conversation with two related billing issues on ORD-4821 AND one unrelated technical issue
    multi = mgr.create_tickets_from_conversation(
        "My name is Eswar Chandra, email eswar.test@gmail.com, phone +91 98765 43210. "
        "1) My invoice ORD-4821 for Python was double charged INR 1499. "
        "2) Also my receipt for ORD-4821 refund status is missing. "
        "3) Separately, I cannot install Power BI on my Mac laptop due to ERR-404.",
        now=t0,
    )
    assert multi.separated_count == 2
    assert multi.grouped_count >= 2
    assert len(multi.tickets) == 2

    billing_tkt = next(t for t in multi.tickets if t["issue_category"] == "billing")
    tech_tkt = next(t for t in multi.tickets if t["issue_category"] == "technical")
    assert len(billing_tkt["grouped_issues"]) == 2
    assert "ORD-4821" in billing_tkt["order_ids"]
    assert tech_tkt["order_ids"] == []

    # Verify handoff summary masks email and phone
    assert "eswar.test@gmail.com" not in billing_tkt["handoff_summary"]
    assert "e***@gmail.com" in billing_tkt["handoff_summary"]
    assert "98765 43210" not in billing_tkt["handoff_summary"]
    assert "[MASKED_PHONE:3210]" in billing_tkt["handoff_summary"]

    # Duplicate submission of the same billing complaint links to existing ticket
    dup = mgr.create_tickets_from_conversation(
        "My name is Eswar Chandra, email eswar.test@gmail.com. My invoice ORD-4821 for Python was double charged INR 1499 and my receipt for ORD-4821 refund status is missing.",
        now=t0 + timedelta(minutes=5),
    )
    assert dup.status == "duplicate_detected"
    assert dup.duplicate_of == billing_tkt["ticket_id"]
    stored_billing = next(t for t in mgr.list_tickets() if t["ticket_id"] == billing_tkt["ticket_id"])
    assert stored_billing["duplicate_count"] == 1
