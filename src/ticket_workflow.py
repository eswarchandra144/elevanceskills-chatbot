"""Task 3: Structured support ticket workflow, priority scoring, skill/workload routing,
business-calendar SLA engine (excluding weekends/holidays), duplicate/grouping logic, and masked handoff.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from rapidfuzz import fuzz

from src.config_loader import AppConfig, TicketingSettings, load_config
from src.monitoring import MonitoringStore, from_iso, to_iso, utc_now
from src.multimodal_ocr import ExtractedEvidence, extract_structured_fields
from src.security import (
    AccessController,
    ActorContext,
    extract_contact_details,
    mask_sensitive_data,
    strip_contact_pii,
)

_CUSTOMER_NAME_RE = re.compile(
    r"(?:my name is|this is|i am|customer(?:\s*name)?\s*[:=-])\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})",
    re.IGNORECASE,
)

_CATEGORY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "billing": ("refund", "invoice", "payment", "charged", "double charge", "emi", "billing", "receipt", "transaction"),
    "technical": ("error", "err-", "http", "crash", "power bi", "powerbi", "sql", "python", "excel", "bug", "mac", "failed"),
    "access": ("login", "password", "account", "locked", "access", "compromise", "hacked", "discord", "portal"),
    "certificate": ("certificate", "lor", "experience letter", "completion"),
}

_MULTI_ISSUE_SPLIT_RE = re.compile(
    r"(?:\b(?:also,?\s*separately|separately|another issue|second issue|unrelated(?:\s+issue)?)\b\s*[:,-]?|(?:^|\s)\d+\)\s+|\n\s*(?:\d+\.|-)\s+)",
    re.IGNORECASE,
)


def _parse_hhmm(value: str) -> time:
    parts = value.strip().split(":")
    return time(hour=int(parts[0]), minute=int(parts[1]))


def _to_tz(dt: datetime, tz_name: str) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(ZoneInfo(tz_name))


def is_business_time(dt: datetime, sla_rules: TicketingSettings) -> bool:
    """Return True if dt falls inside configured business hours, excluding weekends and holidays."""
    local_dt = _to_tz(dt, sla_rules.timezone)
    if local_dt.weekday() in sla_rules.weekend_days:
        return False
    if local_dt.strftime("%Y-%m-%d") in set(sla_rules.holidays):
        return False
    start_t = _parse_hhmm(sla_rules.business_start)
    end_t = _parse_hhmm(sla_rules.business_end)
    cur_t = local_dt.time().replace(tzinfo=None)
    return start_t <= cur_t < end_t


def calculate_business_minutes(start_dt: datetime, end_dt: datetime, sla_rules: TicketingSettings) -> float:
    """Compute elapsed business minutes between start_dt and end_dt, excluding weekends & holidays."""
    s_local = _to_tz(start_dt, sla_rules.timezone)
    e_local = _to_tz(end_dt, sla_rules.timezone)
    if e_local <= s_local:
        return 0.0

    start_t = _parse_hhmm(sla_rules.business_start)
    end_t = _parse_hhmm(sla_rules.business_end)
    holidays = set(sla_rules.holidays)
    weekends = set(sla_rules.weekend_days)
    tz = ZoneInfo(sla_rules.timezone)

    total_seconds = 0.0
    cur_day = s_local.date()
    end_day = e_local.date()
    while cur_day <= end_day:
        if cur_day.weekday() not in weekends and cur_day.strftime("%Y-%m-%d") not in holidays:
            win_start = datetime.combine(cur_day, start_t, tzinfo=tz)
            win_end = datetime.combine(cur_day, end_t, tzinfo=tz)
            overlap_start = max(s_local, win_start)
            overlap_end = min(e_local, win_end)
            if overlap_end > overlap_start:
                total_seconds += (overlap_end - overlap_start).total_seconds()
        cur_day += timedelta(days=1)

    return round(total_seconds / 60.0, 2)


def add_business_minutes(start_dt: datetime, target_minutes: float, sla_rules: TicketingSettings) -> datetime:
    """Calculate the UTC timestamp when target_minutes of business time will have elapsed."""
    if target_minutes <= 0:
        return start_dt.astimezone(timezone.utc)

    cur = _to_tz(start_dt, sla_rules.timezone)
    start_t = _parse_hhmm(sla_rules.business_start)
    end_t = _parse_hhmm(sla_rules.business_end)
    holidays = set(sla_rules.holidays)
    weekends = set(sla_rules.weekend_days)
    tz = ZoneInfo(sla_rules.timezone)
    remaining_sec = target_minutes * 60.0

    for _ in range(365):
        d = cur.date()
        if d.weekday() not in weekends and d.strftime("%Y-%m-%d") not in holidays:
            win_start = datetime.combine(d, start_t, tzinfo=tz)
            win_end = datetime.combine(d, end_t, tzinfo=tz)
            eff_start = max(cur, win_start)
            if eff_start < win_end:
                avail_sec = (win_end - eff_start).total_seconds()
                if avail_sec >= remaining_sec:
                    return (eff_start + timedelta(seconds=remaining_sec)).astimezone(timezone.utc)
                remaining_sec -= avail_sec
        next_day = d + timedelta(days=1)
        cur = datetime.combine(next_day, time(0, 0), tzinfo=tz)

    return cur.astimezone(timezone.utc)


def _infer_category(text: str) -> str:
    low = text.lower()
    best_cat = "general"
    best_hits = 0
    for cat, kws in _CATEGORY_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in low)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat
    return best_cat


def _infer_severity_and_sentiment(text: str, explicit_severity: Optional[str] = None, explicit_sentiment: Optional[str] = None) -> Tuple[str, str]:
    low = text.lower()
    if explicit_severity:
        sev = explicit_severity.lower()
    elif any(k in low for k in ("hacked", "compromise", "unauthorized", "double charge", "charged twice", "legal", "lawyer", "outage", "down", "fraud")):
        sev = "critical"
    elif any(k in low for k in ("urgent", "blocked", "cannot login", "can't login", "failed", "err-", "http 500", "broken", "deadline")):
        sev = "high"
    elif any(k in low for k in ("issue", "error", "problem", "missing", "wrong", "unable")):
        sev = "medium"
    else:
        sev = "low"

    if explicit_sentiment:
        sent = explicit_sentiment.lower()
    elif any(k in low for k in ("asap", "immediately", "urgent", "emergency", "right now")):
        sent = "urgent"
    elif any(k in low for k in ("ridiculous", "unacceptable", "worst", "frustrated", "waste", "still waiting", "horrible")):
        sent = "frustrated"
    elif any(k in low for k in ("oh great", "yeah right", "thanks a lot for nothing", "sure, amazing")):
        sent = "sarcastic"
    elif any(k in low for k in ("not working", "failed", "disappointed", "bad", "issue", "problem")):
        sent = "negative"
    else:
        sent = "neutral"

    return sev, sent


@dataclass
class TicketExtraction:
    customer_name: Optional[str]
    contact_email: Optional[str]
    contact_phone: Optional[str]
    order_ids: List[str]
    products: List[str]
    issue_summary: str
    issue_category: str
    evidence: Dict[str, Any]
    missing_fields: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "customer_name": self.customer_name,
            "contact_email": self.contact_email,
            "contact_phone": self.contact_phone,
            "order_ids": self.order_ids,
            "products": self.products,
            "issue_summary": self.issue_summary,
            "issue_category": self.issue_category,
            "evidence": self.evidence,
            "missing_fields": self.missing_fields,
        }


@dataclass
class TicketResult:
    status: str  # created | duplicate_detected | needs_missing_info | queued_after_hours | queued_unavailable_team
    tickets: List[Dict[str, Any]] = field(default_factory=list)
    duplicate_of: Optional[str] = None
    missing_fields: List[str] = field(default_factory=list)
    clarification_prompt: str = ""
    grouped_count: int = 0
    separated_count: int = 0


class TicketWorkflowManager:
    """Converts unresolved conversations into prioritized, SLA-tracked, routed support tickets."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        *,
        config_path: str | Path | None = None,
        now_fn: Callable[[], datetime] = utc_now,
        monitoring: Optional[MonitoringStore] = None,
    ) -> None:
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
        self.config: AppConfig = load_config(config_path or (self.project_root / "config" / "pipeline_config.yaml"))
        self.now_fn = now_fn
        self.store_dir = self.project_root / "kb_store"
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.store_dir / "tickets.db"
        self.monitoring = monitoring or MonitoringStore(self.store_dir / "monitoring.db")
        self.access = AccessController()
        self._init_db()
        self._ensure_default_agents()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agents (
                    agent_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    skills_json TEXT NOT NULL,
                    available INTEGER NOT NULL,
                    active_tickets INTEGER NOT NULL,
                    max_capacity INTEGER NOT NULL,
                    on_call INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    group_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    customer_name TEXT NOT NULL,
                    masked_contact TEXT NOT NULL,
                    order_ids_json TEXT NOT NULL,
                    products_json TEXT NOT NULL,
                    issue_category TEXT NOT NULL,
                    issue_summary TEXT NOT NULL,
                    grouped_issues_json TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    priority_score REAL NOT NULL,
                    priority_breakdown_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    assigned_agent_id TEXT,
                    routing_queue TEXT NOT NULL,
                    routing_reason TEXT NOT NULL,
                    sla_allowed_minutes INTEGER NOT NULL,
                    sla_due_at TEXT NOT NULL,
                    sla_status TEXT NOT NULL,
                    warning_75_emitted INTEGER NOT NULL DEFAULT 0,
                    escalated INTEGER NOT NULL DEFAULT 0,
                    duplicate_count INTEGER NOT NULL DEFAULT 0,
                    handoff_summary TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runtime_sla_rules (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    rules_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def _ensure_default_agents(self) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) AS cnt FROM agents").fetchone()["cnt"]
            if count > 0:
                return
            defaults = [
                ("agent_billing", "Maya (Billing Specialist)", ["billing", "refund", "payment", "invoice"], 1, 0, 3, 0),
                ("agent_tech", "Arjun (Technical Support)", ["technical", "power bi", "sql", "python", "excel", "access"], 1, 0, 3, 0),
                ("agent_general", "Neha (General Support)", ["general", "certificate", "course", "access"], 1, 0, 4, 0),
                ("agent_oncall", "Rohan (On-Call Escalation)", ["billing", "technical", "access", "general", "on_call"], 1, 0, 3, 1),
            ]
            for aid, name, skills, avail, active, cap, oncall in defaults:
                conn.execute(
                    """
                    INSERT INTO agents (agent_id, name, skills_json, available, active_tickets, max_capacity, on_call)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (aid, name, json.dumps(skills), avail, active, cap, oncall),
                )

    def get_sla_rules(self) -> TicketingSettings:
        """Return effective SLA settings (runtime overrides merged over YAML defaults)."""
        with self._connect() as conn:
            row = conn.execute("SELECT rules_json FROM runtime_sla_rules WHERE id = 1").fetchone()
        if row:
            return TicketingSettings.model_validate(json.loads(row["rules_json"]))
        return self.config.ticketing.model_copy(deep=True)

    def update_sla_rules(
        self,
        updates: Dict[str, Any],
        *,
        actor: ActorContext,
        now: Optional[datetime] = None,
    ) -> TicketingSettings:
        """Update SLA conditions at runtime (admin only) and re-evaluate open tickets."""
        current = now or self.now_fn()
        self.access.require_permission(actor, "kb:configure")
        current_rules = self.get_sla_rules().model_dump()
        for k, v in updates.items():
            if k == "priority_sla_minutes" and isinstance(v, dict):
                merged = dict(current_rules.get("priority_sla_minutes", {}))
                merged.update(v)
                current_rules["priority_sla_minutes"] = merged
            elif k in current_rules:
                current_rules[k] = v

        validated = TicketingSettings.model_validate(current_rules)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runtime_sla_rules (id, rules_json, updated_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET rules_json = excluded.rules_json, updated_at = excluded.updated_at
                """,
                (json.dumps(validated.model_dump()), to_iso(current)),
            )

        self.monitoring.log_audit(
            event_type="sla_rules_updated",
            actor_id=actor.user_id,
            actor_role=actor.role,
            severity="INFO",
            details={"updates": updates},
            timestamp=current,
        )
        self.evaluate_open_tickets_sla(now=current)
        return validated

    def set_agent_availability(
        self,
        agent_id: str,
        *,
        available: Optional[bool] = None,
        active_tickets: Optional[int] = None,
        max_capacity: Optional[int] = None,
    ) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM agents WHERE agent_id = ?", (agent_id,)).fetchone()
            if not row:
                raise ValueError(f"Unknown agent '{agent_id}'.")
            new_avail = (1 if available else 0) if available is not None else row["available"]
            new_active = active_tickets if active_tickets is not None else row["active_tickets"]
            new_cap = max_capacity if max_capacity is not None else row["max_capacity"]
            conn.execute(
                "UPDATE agents SET available = ?, active_tickets = ?, max_capacity = ? WHERE agent_id = ?",
                (new_avail, new_active, new_cap, agent_id),
            )

    def list_agents(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM agents ORDER BY agent_id ASC").fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["skills"] = json.loads(item.pop("skills_json"))
            item["available"] = bool(item["available"])
            item["on_call"] = bool(item["on_call"])
            out.append(item)
        return out

    def extract_ticket_fields(
        self,
        conversation_text: str,
        *,
        customer_name: Optional[str] = None,
        contact_email: Optional[str] = None,
        contact_phone: Optional[str] = None,
        attachment_evidence: Optional[Dict[str, Any]] = None,
    ) -> TicketExtraction:
        """Extract customer, order, product, issue, evidence, and contact details without inventing missing fields."""
        extracted_ev: ExtractedEvidence = extract_structured_fields(conversation_text)

        name = customer_name
        if not name:
            nm = _CUSTOMER_NAME_RE.search(conversation_text)
            if nm:
                name = nm.group(1).strip()

        ext_email, ext_phone = extract_contact_details(conversation_text)
        email = contact_email or ext_email
        phone = contact_phone or ext_phone

        order_ids = list(extracted_ev.order_ids)
        products = list(extracted_ev.product_info)
        error_codes = list(extracted_ev.error_codes)
        amounts = list(extracted_ev.amounts)
        dates = list(extracted_ev.dates)

        if attachment_evidence:
            for oid in attachment_evidence.get("order_ids", []):
                if oid not in order_ids:
                    order_ids.append(oid)
            for prod in attachment_evidence.get("product_info", []):
                if prod not in products:
                    products.append(prod)
            for err in attachment_evidence.get("error_codes", []):
                if err not in error_codes:
                    error_codes.append(err)

        category = _infer_category(conversation_text)
        summary = re.sub(r"\s+", " ", conversation_text.strip())[:240]

        missing: List[str] = []
        mandatory = set(self.get_sla_rules().mandatory_fields)
        if "customer" in mandatory and not name:
            missing.append("customer_name")
        if "contact" in mandatory and not (email or phone):
            missing.append("contact_details")
        if "product" in mandatory and not products:
            missing.append("product")
        if "issue" in mandatory and len(summary) < 8:
            missing.append("issue_description")
        if category == "billing" and not order_ids:
            missing.append("order_id")

        evidence_payload = {
            "error_codes": error_codes,
            "amounts": amounts,
            "dates": dates,
            "attachments": attachment_evidence.get("attachments", []) if attachment_evidence else [],
        }

        return TicketExtraction(
            customer_name=name,
            contact_email=email,
            contact_phone=phone,
            order_ids=order_ids,
            products=products,
            issue_summary=summary,
            issue_category=category,
            evidence=evidence_payload,
            missing_fields=missing,
        )

    def calculate_priority(
        self,
        *,
        issue_text: str,
        waiting_minutes: float = 0.0,
        customer_impact: str = "single_user",
        explicit_severity: Optional[str] = None,
        explicit_sentiment: Optional[str] = None,
        sla_rules: Optional[TicketingSettings] = None,
    ) -> Tuple[str, float, Dict[str, Any]]:
        """Score priority (P1..P4) using severity, sentiment, waiting time, customer impact, and SLA rules."""
        rules = sla_rules or self.get_sla_rules()
        severity, sentiment = _infer_severity_and_sentiment(issue_text, explicit_severity, explicit_sentiment)

        sev_points = {"critical": 40.0, "high": 28.0, "medium": 16.0, "low": 6.0}.get(severity, 12.0)
        sent_points = {
            "urgent": 22.0,
            "frustrated": 18.0,
            "sarcastic": 16.0,
            "negative": 12.0,
            "neutral": 4.0,
            "positive": 0.0,
        }.get(sentiment, 4.0)
        wait_points = min(20.0, max(0.0, float(waiting_minutes) / 3.0))
        impact_points = {
            "enterprise": 20.0,
            "multi_user": 16.0,
            "financial_loss": 15.0,
            "blocked_deadline": 14.0,
            "single_user": 6.0,
            "low": 2.0,
        }.get(customer_impact.lower(), 6.0)

        # Tighter P1 SLA rules slightly increase urgency boost if wait time is close to SLA
        p1_limit = float(rules.priority_sla_minutes.get("P1", 60))
        sla_pressure = min(8.0, (waiting_minutes / max(1.0, p1_limit)) * 8.0)

        score = round(min(100.0, sev_points + sent_points + wait_points + impact_points + sla_pressure), 2)
        if score >= 75.0:
            priority = "P1"
        elif score >= 50.0:
            priority = "P2"
        elif score >= 25.0:
            priority = "P3"
        else:
            priority = "P4"

        breakdown = {
            "severity": severity,
            "severity_points": sev_points,
            "sentiment": sentiment,
            "sentiment_points": sent_points,
            "waiting_minutes": waiting_minutes,
            "wait_points": round(wait_points, 2),
            "customer_impact": customer_impact,
            "impact_points": impact_points,
            "sla_pressure_points": round(sla_pressure, 2),
            "total_score": score,
        }
        return priority, score, breakdown

    def _segment_and_group_issues(self, conversation_text: str) -> List[List[Tuple[str, str, List[str]]]]:
        """Split multi-issue conversations, grouping related issues and separating unrelated ones."""
        raw_parts = [p.strip(" ;,-") for p in _MULTI_ISSUE_SPLIT_RE.split(conversation_text) if p and p.strip(" ;,-")]
        if len(raw_parts) <= 1:
            cat = _infer_category(conversation_text)
            ords = extract_structured_fields(conversation_text).order_ids
            return [[(conversation_text.strip(), cat, ords)]]

        threshold = self.get_sla_rules().related_similarity_threshold * 100.0
        groups: List[List[Tuple[str, str, List[str]]]] = []
        for part in raw_parts:
            # Skip pure greeting / contact-info preamble (e.g. before "1)")
            stripped = strip_contact_pii(_CUSTOMER_NAME_RE.sub("", part))
            stripped = re.sub(r"\b(?:hi|hello|my|email|is|phone|contact|name)\b", "", stripped, flags=re.IGNORECASE)
            stripped = re.sub(r"[^a-zA-Z0-9]+", " ", stripped).strip()
            if len(stripped) < 12:
                continue
            cat = _infer_category(part)
            ords = extract_structured_fields(part).order_ids
            placed = False
            for grp in groups:
                rep_text, rep_cat, rep_ords = grp[0]
                same_order = bool(ords and rep_ords and (set(ords) & set(rep_ords)))
                diff_order = bool(ords and rep_ords and not (set(ords) & set(rep_ords)))
                sim = fuzz.token_set_ratio(part.lower(), rep_text.lower())
                if not diff_order and (same_order or (cat == rep_cat and sim >= threshold)):
                    grp.append((part, cat, ords))
                    placed = True
                    break
            if not placed:
                groups.append([(part, cat, ords)])

        if not groups:
            cat = _infer_category(conversation_text)
            ords = extract_structured_fields(conversation_text).order_ids
            return [[(conversation_text.strip(), cat, ords)]]
        return groups

    def _find_duplicate_ticket(
        self,
        *,
        customer_name: str,
        order_ids: List[str],
        issue_summary: str,
    ) -> Optional[sqlite3.Row]:
        threshold = self.get_sla_rules().duplicate_similarity_threshold * 100.0
        with self._connect() as conn:
            open_rows = conn.execute(
                "SELECT * FROM tickets WHERE status NOT IN ('resolved', 'closed') ORDER BY created_at DESC"
            ).fetchall()

        norm_new = issue_summary.lower()
        new_orders = {o.upper() for o in order_ids}
        for row in open_rows:
            existing_orders = {o.upper() for o in json.loads(row["order_ids_json"])}
            # Different order IDs are not duplicates
            if new_orders and existing_orders and not (new_orders & existing_orders):
                continue
            sim = fuzz.token_set_ratio(norm_new, row["issue_summary"].lower())
            same_customer = row["customer_name"].lower() == customer_name.lower()
            if (same_customer or (new_orders & existing_orders)) and sim >= threshold:
                return row
        return None

    def _route_ticket(
        self,
        *,
        category: str,
        products: List[str],
        priority: str,
        now: datetime,
        sla_rules: TicketingSettings,
    ) -> Tuple[str, Optional[str], str, str]:
        """Select agent/queue based on business hours, skills, availability, and current workload."""
        in_hours = is_business_time(now, sla_rules)
        desired_skills = [category.lower()] + [p.lower() for p in products]
        agents = self.list_agents()

        if not in_hours:
            if priority == "P1":
                oncall = [
                    a for a in agents
                    if a["on_call"] and a["available"] and a["active_tickets"] < a["max_capacity"]
                ]
                if oncall:
                    chosen = min(oncall, key=lambda a: a["active_tickets"] / max(1, a["max_capacity"]))
                    return "assigned", chosen["agent_id"], "on_call_queue", "after_hours_urgent_on_call_assigned"
            return "queued_after_hours", None, "after_hours_next_business_day", "received_outside_business_hours"

        eligible_skilled = [
            a for a in agents
            if a["available"]
            and a["active_tickets"] < a["max_capacity"]
            and any(sk in [s.lower() for s in a["skills"]] for sk in desired_skills)
        ]
        if eligible_skilled:
            chosen = min(eligible_skilled, key=lambda a: (a["on_call"], a["active_tickets"] / max(1, a["max_capacity"])))
            return "assigned", chosen["agent_id"], f"{category}_team", "matched_skill_and_lowest_workload"

        eligible_general = [
            a for a in agents
            if a["available"]
            and a["active_tickets"] < a["max_capacity"]
            and "general" in [s.lower() for s in a["skills"]]
        ]
        if eligible_general:
            chosen = min(eligible_general, key=lambda a: (a["on_call"], a["active_tickets"] / max(1, a["max_capacity"])))
            return "assigned", chosen["agent_id"], "general_fallback_team", "specialized_team_unavailable_routed_general"

        return "queued_unavailable_team", None, "unavailable_team_fallback", "no_available_agent_under_capacity"

    def _build_masked_handoff(
        self,
        *,
        ticket_id: str,
        customer_name: str,
        contact_raw: str,
        order_ids: List[str],
        products: List[str],
        priority: str,
        priority_score: float,
        routing_queue: str,
        assigned_agent_id: Optional[str],
        grouped_issues: List[str],
        evidence: Dict[str, Any],
    ) -> str:
        raw_summary = (
            f"Ticket {ticket_id} | Priority: {priority} ({priority_score}) | Queue: {routing_queue} "
            f"| Agent: {assigned_agent_id or 'unassigned'}\n"
            f"Customer: {customer_name} | Contact: {contact_raw}\n"
            f"Order IDs: {', '.join(order_ids) or 'None'} | Products: {', '.join(products) or 'None'}\n"
            f"Evidence: {json.dumps(evidence, ensure_ascii=False)}\n"
            f"Issues: {' || '.join(grouped_issues)}"
        )
        return mask_sensitive_data(raw_summary)

    def create_tickets_from_conversation(
        self,
        messages: List[str] | str,
        *,
        customer_name: Optional[str] = None,
        contact_email: Optional[str] = None,
        contact_phone: Optional[str] = None,
        waiting_minutes: float = 0.0,
        customer_impact: str = "single_user",
        explicit_severity: Optional[str] = None,
        explicit_sentiment: Optional[str] = None,
        attachment_evidence: Optional[Dict[str, Any]] = None,
        actor: ActorContext = ActorContext(user_id="chatbot", role="support_agent"),
        now: Optional[datetime] = None,
    ) -> TicketResult:
        """Convert an unresolved conversation into one or more structured, SLA-tracked tickets."""
        current = now or self.now_fn()
        full_text = "\n".join(messages) if isinstance(messages, list) else str(messages)

        base_ext = self.extract_ticket_fields(
            full_text,
            customer_name=customer_name,
            contact_email=contact_email,
            contact_phone=contact_phone,
            attachment_evidence=attachment_evidence,
        )
        if base_ext.missing_fields:
            missing_str = ", ".join(base_ext.missing_fields)
            return TicketResult(
                status="needs_missing_info",
                missing_fields=base_ext.missing_fields,
                clarification_prompt=(
                    f"Before I create your support ticket, please provide the missing required details: {missing_str}."
                ),
            )

        rules = self.get_sla_rules()
        groups = self._segment_and_group_issues(full_text)
        group_id = f"GRP-{uuid.uuid4().hex[:8].upper()}"
        created_tickets: List[Dict[str, Any]] = []
        dup_ticket_id: Optional[str] = None

        cust_name = base_ext.customer_name or "Unknown Customer"
        contact_raw = " / ".join(x for x in (base_ext.contact_email, base_ext.contact_phone) if x)
        masked_contact = mask_sensitive_data(contact_raw)

        for grp in groups:
            grp_texts = [item[0] for item in grp]
            grp_cat = grp[0][1]
            combined_grp_text = " ; ".join(grp_texts)

            seg_ext = extract_structured_fields(combined_grp_text)
            grp_orders = seg_ext.order_ids if len(groups) > 1 else (seg_ext.order_ids or base_ext.order_ids)
            grp_products = seg_ext.product_info or base_ext.products

            # Duplicate check against existing open tickets
            dup_row = self._find_duplicate_ticket(
                customer_name=cust_name,
                order_ids=grp_orders,
                issue_summary=combined_grp_text,
            )
            if dup_row is not None:
                dup_ticket_id = dup_row["ticket_id"]
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE tickets SET duplicate_count = duplicate_count + 1, updated_at = ? WHERE ticket_id = ?",
                        (to_iso(current), dup_ticket_id),
                    )
                self.monitoring.log_audit(
                    event_type="ticket_duplicate_detected",
                    actor_id=actor.user_id,
                    actor_role=actor.role,
                    severity="INFO",
                    details={"duplicate_of": dup_ticket_id, "customer": cust_name},
                    timestamp=current,
                )
                created_tickets.append(
                    {
                        "ticket_id": dup_ticket_id,
                        "duplicate": True,
                        "duplicate_of": dup_ticket_id,
                        "status": dup_row["status"],
                        "handoff_summary": dup_row["handoff_summary"],
                    }
                )
                continue

            priority, p_score, p_breakdown = self.calculate_priority(
                issue_text=combined_grp_text,
                waiting_minutes=waiting_minutes,
                customer_impact=customer_impact,
                explicit_severity=explicit_severity,
                explicit_sentiment=explicit_sentiment,
                sla_rules=rules,
            )
            allowed_min = int(rules.priority_sla_minutes.get(priority, 480))
            sla_due = add_business_minutes(current, allowed_min, rules)

            route_status, agent_id, queue_name, route_reason = self._route_ticket(
                category=grp_cat,
                products=grp_products,
                priority=priority,
                now=current,
                sla_rules=rules,
            )
            if agent_id:
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE agents SET active_tickets = active_tickets + 1 WHERE agent_id = ?",
                        (agent_id,),
                    )
            elif route_status == "queued_unavailable_team":
                self.monitoring.log_audit(
                    event_type="ticket_team_unavailable",
                    actor_id=actor.user_id,
                    actor_role=actor.role,
                    severity="WARNING",
                    details={"category": grp_cat, "priority": priority},
                    timestamp=current,
                )

            ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
            handoff = self._build_masked_handoff(
                ticket_id=ticket_id,
                customer_name=cust_name,
                contact_raw=contact_raw,
                order_ids=grp_orders,
                products=grp_products,
                priority=priority,
                priority_score=p_score,
                routing_queue=queue_name,
                assigned_agent_id=agent_id,
                grouped_issues=grp_texts,
                evidence=base_ext.evidence,
            )

            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO tickets (
                        ticket_id, group_id, created_at, updated_at, customer_name, masked_contact,
                        order_ids_json, products_json, issue_category, issue_summary,
                        grouped_issues_json, evidence_json, priority, priority_score,
                        priority_breakdown_json, status, assigned_agent_id, routing_queue,
                        routing_reason, sla_allowed_minutes, sla_due_at, sla_status, handoff_summary
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'within_sla', ?)
                    """,
                    (
                        ticket_id,
                        group_id,
                        to_iso(current),
                        to_iso(current),
                        cust_name,
                        masked_contact,
                        json.dumps(grp_orders),
                        json.dumps(grp_products),
                        grp_cat,
                        combined_grp_text[:240],
                        json.dumps(grp_texts, ensure_ascii=False),
                        json.dumps(base_ext.evidence, ensure_ascii=False),
                        priority,
                        p_score,
                        json.dumps(p_breakdown),
                        route_status,
                        agent_id,
                        queue_name,
                        route_reason,
                        allowed_min,
                        to_iso(sla_due),
                        handoff,
                    ),
                )

            self.monitoring.log_audit(
                event_type="ticket_created",
                actor_id=actor.user_id,
                actor_role=actor.role,
                severity="INFO",
                details={
                    "ticket_id": ticket_id,
                    "priority": priority,
                    "queue": queue_name,
                    "agent": agent_id,
                    "handoff": handoff,
                },
                timestamp=current,
            )
            created_tickets.append(
                {
                    "ticket_id": ticket_id,
                    "group_id": group_id,
                    "duplicate": False,
                    "customer_name": cust_name,
                    "masked_contact": masked_contact,
                    "order_ids": grp_orders,
                    "products": grp_products,
                    "issue_category": grp_cat,
                    "grouped_issues": grp_texts,
                    "priority": priority,
                    "priority_score": p_score,
                    "priority_breakdown": p_breakdown,
                    "status": route_status,
                    "assigned_agent_id": agent_id,
                    "routing_queue": queue_name,
                    "routing_reason": route_reason,
                    "sla_allowed_minutes": allowed_min,
                    "sla_due_at": to_iso(sla_due),
                    "sla_status": "within_sla",
                    "handoff_summary": handoff,
                }
            )

        all_dups = all(t.get("duplicate") for t in created_tickets)
        if all_dups and dup_ticket_id:
            status = "duplicate_detected"
        elif len(created_tickets) == 1:
            status = created_tickets[0]["status"]
        else:
            status = "created_multiple"

        grouped_total = sum(len(g) for g in groups if len(g) > 1)
        return TicketResult(
            status=status,
            tickets=created_tickets,
            duplicate_of=dup_ticket_id if all_dups else None,
            grouped_count=grouped_total,
            separated_count=len(groups),
        )

    def evaluate_open_tickets_sla(self, *, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Evaluate SLA elapsed business time, emit 75% warnings, and auto-escalate breaches."""
        current = now or self.now_fn()
        rules = self.get_sla_rules()
        warning_ratio = float(rules.sla_warning_ratio)
        updates: List[Dict[str, Any]] = []

        with self._connect() as conn:
            open_rows = conn.execute(
                "SELECT * FROM tickets WHERE status NOT IN ('resolved', 'closed')"
            ).fetchall()

            for row in open_rows:
                created_at = from_iso(row["created_at"])
                allowed = int(rules.priority_sla_minutes.get(row["priority"], row["sla_allowed_minutes"]))
                elapsed = calculate_business_minutes(created_at, current, rules)
                consumed_ratio = elapsed / max(1.0, float(allowed))
                new_due = add_business_minutes(created_at, allowed, rules)

                warning_emitted = int(row["warning_75_emitted"])
                escalated = int(row["escalated"])
                new_status = row["status"]
                sla_status = "within_sla"

                if consumed_ratio >= 1.0:
                    sla_status = "breached"
                    if not escalated:
                        escalated = 1
                        new_status = "escalated"
                        self.monitoring.log_audit(
                            event_type="sla_breach_escalated",
                            actor_id="sla_monitor",
                            actor_role="system",
                            severity="CRITICAL",
                            details={
                                "ticket_id": row["ticket_id"],
                                "elapsed_business_min": elapsed,
                                "allowed_min": allowed,
                            },
                            timestamp=current,
                        )
                elif consumed_ratio >= warning_ratio:
                    sla_status = "warning_75"
                    if not warning_emitted:
                        warning_emitted = 1
                        self.monitoring.log_audit(
                            event_type="sla_warning_75",
                            actor_id="sla_monitor",
                            actor_role="system",
                            severity="WARNING",
                            details={
                                "ticket_id": row["ticket_id"],
                                "consumed_pct": round(consumed_ratio * 100, 1),
                                "elapsed_business_min": elapsed,
                                "allowed_min": allowed,
                            },
                            timestamp=current,
                        )

                conn.execute(
                    """
                    UPDATE tickets
                    SET sla_allowed_minutes = ?, sla_due_at = ?, sla_status = ?,
                        warning_75_emitted = ?, escalated = ?, status = ?, updated_at = ?
                    WHERE ticket_id = ?
                    """,
                    (
                        allowed,
                        to_iso(new_due),
                        sla_status,
                        warning_emitted,
                        escalated,
                        new_status,
                        to_iso(current),
                        row["ticket_id"],
                    ),
                )
                updates.append(
                    {
                        "ticket_id": row["ticket_id"],
                        "priority": row["priority"],
                        "elapsed_business_min": elapsed,
                        "allowed_min": allowed,
                        "consumed_pct": round(consumed_ratio * 100, 1),
                        "sla_status": sla_status,
                        "escalated": bool(escalated),
                    }
                )
        return updates

    def list_tickets(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM tickets ORDER BY created_at DESC").fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["order_ids"] = json.loads(item.pop("order_ids_json"))
            item["products"] = json.loads(item.pop("products_json"))
            item["grouped_issues"] = json.loads(item.pop("grouped_issues_json"))
            item["evidence"] = json.loads(item.pop("evidence_json"))
            item["priority_breakdown"] = json.loads(item.pop("priority_breakdown_json"))
            item["warning_75_emitted"] = bool(item["warning_75_emitted"])
            item["escalated"] = bool(item["escalated"])
            out.append(item)
        return out
