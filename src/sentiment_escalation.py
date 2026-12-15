"""Task 5: Multilingual sentiment analysis (6 states), history-aware confidence scoring,
policy-preserving tone adaptation, high-risk/time/repeated-negative escalation, and after-hours queues.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from src.config_loader import AppConfig, TicketingSettings, load_config
from src.monitoring import MonitoringStore, from_iso, to_iso, utc_now
from src.security import ActorContext, mask_sensitive_data
from src.ticket_workflow import is_business_time

_PRAISE_RE = re.compile(
    r"\b(?:great|awesome|amazing|wonderful|fantastic|perfect|love|brilliant|bravo|thank(?:s| you)?|maravilla|genial|excelente|gracias|parfait|merci|formidable|badhiya|shukriya|dhanyavaad)\b",
    re.IGNORECASE,
)
_FAILURE_DELAY_RE = re.compile(
    r"\b(?:broken|failed|failing|error|err[-_]?\d+|not working|doesn'?t work|still waiting|for (?:days|weeks|hours)|nobody replied|no reply|ignored|charged twice|double charge|nothing works|still down|fallo|no funciona|problème|erreur|ne marche pas|nahi chal|bekaar|band)\b",
    re.IGNORECASE,
)
_EXPLICIT_SARCASM_RE = re.compile(
    r"(?:\boh great\b|\byeah right\b|\bthanks a lot for nothing\b|\bsure,\s*amazing\b|\bwonderful job breaking\b|\bbest (?:service|support) ever\b|\bwaah kya\b|\bqué maravilla\b|\bsuper,\s*vraiment génial\b|🙄)",
    re.IGNORECASE,
)
_URGENT_RE = re.compile(
    r"\b(?:urgent|urgently|asap|immediately|right now|emergency|deadline|urgente|ahora mismo|immediatement|tout de suite|turant|abhi|jaldi)\b",
    re.IGNORECASE,
)
_FRUSTRATED_RE = re.compile(
    r"\b(?:ridiculous|unacceptable|fed up|tired of|still waiting|how many times|waste of time|pathetic|useless|horrible|worst|infuriating|harto|inacceptable|insupportable|pareshan|bakwas|bekaar)\b",
    re.IGNORECASE,
)
_NEGATIVE_RE = re.compile(
    r"\b(?:not working|doesn'?t work|failed|broken|error|issue|problem|wrong|disappointed|bad|missing|unable|cannot|can'?t|complaint|refund|problema|fallo|queja|problème|erreur|plainte|nahi chal|galat|dikkat|samasya|shikayat)\b",
    re.IGNORECASE,
)
_POSITIVE_RE = re.compile(
    r"\b(?:thank(?:s| you)?|helpful|solved|fixed|working now|happy|appreciated|good job|gracias|excelente|merci|parfait|dhanyavaad|shukriya|achha)\b",
    re.IGNORECASE,
)

_HIGH_RISK_PATTERNS: Dict[str, re.Pattern[str]] = {
    "account_compromise": re.compile(
        r"\b(?:hacked|compromised|account compromise|unauthorized (?:login|access)|suspicious login|someone else (?:logged|accessed)|password changed without|cuenta hackeada|compte piraté|account hack)\b",
        re.IGNORECASE,
    ),
    "duplicate_payment": re.compile(
        r"\b(?:charged twice|double charge|duplicate payment|paid twice|deducted twice|debited twice|two charges|doble cobro|cobrado dos veces|double prélèvement|facturé deux fois|do baar paisa)\b",
        re.IGNORECASE,
    ),
    "legal_threat": re.compile(
        r"\b(?:lawyer|legal action|legal notice|legal counsel|sue|lawsuit|attorney|consumer court|ombudsman|regulatory complaint|abogado|demanda|avocat|poursuites|kanooni)\b",
        re.IGNORECASE,
    ),
}

_NEGATIVE_FAMILY = {"negative", "frustrated", "sarcastic", "urgent"}


def _next_business_opening(dt: datetime, rules: TicketingSettings) -> datetime:
    """Find the next business opening timestamp excluding weekends and holidays."""
    tz = ZoneInfo(rules.timezone)
    local_dt = dt.replace(tzinfo=timezone.utc).astimezone(tz) if dt.tzinfo is None else dt.astimezone(tz)
    parts = rules.business_start.split(":")
    start_t = time(hour=int(parts[0]), minute=int(parts[1]))
    weekends = set(rules.weekend_days)
    holidays = set(rules.holidays)

    # Check today first if before business_start, then walk forward
    for day_offset in range(0, 30):
        cand_day = local_dt.date() + timedelta(days=day_offset)
        if cand_day.weekday() in weekends or cand_day.strftime("%Y-%m-%d") in holidays:
            continue
        opening = datetime.combine(cand_day, start_t, tzinfo=tz)
        if opening > local_dt:
            return opening.astimezone(timezone.utc)
    return (local_dt + timedelta(days=1)).astimezone(timezone.utc)


@dataclass
class SentimentResult:
    sentiment: str  # positive | neutral | negative | frustrated | urgent | sarcastic
    confidence: float
    high_risk_triggers: List[str] = field(default_factory=list)
    signals: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sentiment": self.sentiment,
            "confidence": self.confidence,
            "high_risk_triggers": self.high_risk_triggers,
            "signals": self.signals,
        }


@dataclass
class ToneAndEscalationResult:
    sentiment: SentimentResult
    tone_used: str
    adapted_response: str
    escalated: bool
    escalation_id: Optional[str] = None
    escalation_reason: str = ""
    activated_condition: str = ""
    queue: str = "bot_active"
    scheduled_for: Optional[str] = None
    conversation_summary: str = ""
    after_hours: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sentiment": self.sentiment.to_dict(),
            "tone_used": self.tone_used,
            "adapted_response": self.adapted_response,
            "escalated": self.escalated,
            "escalation_id": self.escalation_id,
            "escalation_reason": self.escalation_reason,
            "activated_condition": self.activated_condition,
            "queue": self.queue,
            "scheduled_for": self.scheduled_for,
            "conversation_summary": self.conversation_summary,
            "after_hours": self.after_hours,
        }


def analyze_sentiment(
    message: str,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
) -> SentimentResult:
    """Classify multilingual message + history into positive/neutral/negative/frustrated/urgent/sarcastic."""
    text = (message or "").strip()
    history = conversation_history or []
    signals: List[str] = []

    high_risk: List[str] = []
    for label, pat in _HIGH_RISK_PATTERNS.items():
        if pat.search(text):
            high_risk.append(label)

    prior_neg_count = sum(1 for h in history if h.get("sentiment") in _NEGATIVE_FAMILY)
    has_praise = bool(_PRAISE_RE.search(text))
    has_failure = bool(_FAILURE_DELAY_RE.search(text))
    explicit_sarc = bool(_EXPLICIT_SARCASM_RE.search(text))
    has_urgent = bool(_URGENT_RE.search(text))
    has_frustrated = bool(_FRUSTRATED_RE.search(text))
    has_negative = bool(_NEGATIVE_RE.search(text)) or has_failure
    has_positive = bool(_POSITIVE_RE.search(text)) or has_praise

    # 1. Sarcasm: explicit sarcastic cue, praise+failure contrast, or praise right after negative turns + negative cue
    if explicit_sarc or (has_praise and has_failure) or (has_praise and prior_neg_count >= 1 and ("..." in text or "!" in text)):
        signals.append("sarcastic_contrast_or_idiom")
        conf = 0.91 if (explicit_sarc or (has_praise and has_failure)) else 0.80
        return SentimentResult(sentiment="sarcastic", confidence=conf, high_risk_triggers=high_risk, signals=signals)

    # 2. Urgent
    if has_urgent:
        signals.append("urgent_keyword")
        conf = 0.92 if (has_negative or has_frustrated or high_risk) else 0.85
        return SentimentResult(sentiment="urgent", confidence=conf, high_risk_triggers=high_risk, signals=signals)

    # 3. Frustrated (explicit frustration, or repeated negative turns stacking into frustration)
    if has_frustrated or (has_negative and prior_neg_count >= 1) or (text.count("!") >= 2 and has_negative):
        signals.append("frustration_or_repeated_negative_history")
        conf = 0.88 if has_frustrated else 0.78
        return SentimentResult(sentiment="frustrated", confidence=conf, high_risk_triggers=high_risk, signals=signals)

    # 4. Negative
    if has_negative:
        signals.append("negative_issue_cue")
        return SentimentResult(sentiment="negative", confidence=0.82, high_risk_triggers=high_risk, signals=signals)

    # 5. Positive (only when free of failure/negative indicators)
    if has_positive and not high_risk:
        signals.append("positive_appreciation")
        return SentimentResult(sentiment="positive", confidence=0.88, high_risk_triggers=high_risk, signals=signals)

    # 6. Neutral fallback (including calm high-risk reports)
    signals.append("neutral_informational")
    return SentimentResult(sentiment="neutral", confidence=0.76, high_risk_triggers=high_risk, signals=signals)


_TONE_PREFIXES: Dict[str, Dict[str, str]] = {
    "en": {
        "frustrated": "I understand how frustrating this delay has been, and I want to help get this resolved.",
        "sarcastic": "I hear your frustration with how this went, and I take your concern seriously.",
        "negative": "I am sorry you ran into this issue.",
        "urgent": "I understand this is time-sensitive and am prioritizing it right away.",
        "positive": "Glad to hear that helped!",
        "neutral": "",
    },
    "es": {
        "frustrated": "Entiendo lo frustrante que ha sido esta situación y quiero ayudar a resolverlo.",
        "sarcastic": "Lamento sinceramente la mala experiencia y tomo su comentario muy en serio.",
        "negative": "Lamento que haya tenido este inconveniente.",
        "urgent": "Entiendo que es urgente y lo estoy priorizando de inmediato.",
        "positive": "¡Nos alegra saber que fue útil!",
        "neutral": "",
    },
    "hi": {
        "frustrated": "Main samajh sakta hoon ki yeh delay kitna pareshani bhara raha hai, aur main isse jaldi solve karne mein madad karunga.",
        "sarcastic": "Aapki narazgi bilkul samajh aati hai aur hum is samasya ko gambhirta se le rahe hain.",
        "negative": "Khed hai ki aapko yeh samasya aayi.",
        "urgent": "Yeh mamla urgent hai, isliye hum isse turant priority de rahe hain.",
        "positive": "Khushi hui ki yeh madadgar raha!",
        "neutral": "",
    },
    "fr": {
        "frustrated": "Je comprends à quel point cette situation est frustrante et je vais vous aider à la résoudre.",
        "sarcastic": "Je prends votre mécontentement très au sérieux et je regrette cette expérience.",
        "negative": "Je suis désolé pour ce désagrément.",
        "urgent": "Je comprends l'urgence de votre demande et je la traite en priorité.",
        "positive": "Ravi d'apprendre que cela vous a aidé !",
        "neutral": "",
    },
}


def adapt_response_tone(
    policy_answer: str,
    sentiment_label: str,
    *,
    language: str = "en",
) -> tuple[str, str]:
    """Adjust response tone to match sentiment without modifying any policy facts."""
    tone_map = {
        "frustrated": "empathetic_calm",
        "sarcastic": "empathetic_accountable",
        "negative": "apologetic_helpful",
        "urgent": "concise_priority",
        "positive": "warm_appreciative",
        "neutral": "clear_neutral",
    }
    tone_name = tone_map.get(sentiment_label, "clear_neutral")
    lang_dict = _TONE_PREFIXES.get(language, _TONE_PREFIXES["en"])
    prefix = lang_dict.get(sentiment_label, "")
    if not prefix:
        return tone_name, policy_answer
    return tone_name, f"{prefix} {policy_answer}".strip()


class SentimentEscalationEngine:
    """Manages multilingual sentiment tracking, tone adaptation, and escalation/after-hours routing."""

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
        self.db_path = self.store_dir / "sentiment.db"
        self.monitoring = monitoring or MonitoringStore(self.store_dir / "monitoring.db")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sentiment_sessions (
                    session_id TEXT PRIMARY KEY,
                    first_negative_at TEXT,
                    negative_count INTEGER NOT NULL DEFAULT 0,
                    resolved INTEGER NOT NULL DEFAULT 0,
                    escalated INTEGER NOT NULL DEFAULT 0,
                    last_message_at TEXT NOT NULL,
                    history_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS escalations (
                    escalation_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    activated_condition TEXT NOT NULL,
                    queue TEXT NOT NULL,
                    scheduled_for TEXT,
                    conversation_summary TEXT NOT NULL
                )
                """
            )

    def _calendar_rules(self) -> TicketingSettings:
        s = self.config.sentiment
        return TicketingSettings(
            timezone=s.timezone,
            business_start=s.business_start,
            business_end=s.business_end,
            weekend_days=s.weekend_days,
            holidays=s.holidays,
        )

    def mark_resolved(self, session_id: str, *, now: Optional[datetime] = None) -> None:
        current = now or self.now_fn()
        with self._connect() as conn:
            conn.execute(
                "UPDATE sentiment_sessions SET resolved = 1, last_message_at = ? WHERE session_id = ?",
                (to_iso(current), session_id),
            )

    def _build_masked_summary(self, history: List[Dict[str, Any]]) -> str:
        snippets = [
            f"[{h.get('sentiment', 'neutral')}] {h.get('message', '')}"
            for h in history[-6:]
        ]
        return mask_sensitive_data(" | ".join(snippets))

    def _record_escalation(
        self,
        *,
        session_id: str,
        reason: str,
        activated_condition: str,
        queue: str,
        scheduled_for: Optional[datetime],
        summary: str,
        actor: ActorContext,
        now: datetime,
    ) -> str:
        esc_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
        sched_iso = to_iso(scheduled_for) if scheduled_for else None
        masked_summary = mask_sensitive_data(summary)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO escalations (
                    escalation_id, session_id, timestamp, reason,
                    activated_condition, queue, scheduled_for, conversation_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (esc_id, session_id, to_iso(now), reason, activated_condition, queue, sched_iso, masked_summary),
            )
            conn.execute(
                "UPDATE sentiment_sessions SET escalated = 1 WHERE session_id = ?",
                (session_id,),
            )

        self.monitoring.log_audit(
            event_type="sentiment_escalation",
            actor_id=actor.user_id,
            actor_role=actor.role,
            severity="CRITICAL",
            details={
                "escalation_id": esc_id,
                "session_id": session_id,
                "reason": reason,
                "activated_condition": activated_condition,
                "queue": queue,
                "scheduled_for": sched_iso,
                "conversation_summary": masked_summary,
            },
            timestamp=now,
        )
        return esc_id

    def process_message(
        self,
        *,
        session_id: str,
        message: str,
        policy_answer: str,
        language: str = "en",
        actor: ActorContext = ActorContext(user_id="guest", role="customer"),
        now: Optional[datetime] = None,
        resolved: bool = False,
    ) -> ToneAndEscalationResult:
        """Analyze sentiment + history, adapt tone preserving policy, and evaluate escalation & queues."""
        current = now or self.now_fn()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sentiment_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()

        history: List[Dict[str, Any]] = json.loads(row["history_json"]) if row else []
        first_neg_at = from_iso(row["first_negative_at"]) if (row and row["first_negative_at"]) else None
        neg_count = int(row["negative_count"]) if row else 0

        sent_res = analyze_sentiment(message, conversation_history=history)
        history.append(
            {
                "timestamp": to_iso(current),
                "message": mask_sensitive_data(message),
                "sentiment": sent_res.sentiment,
                "confidence": sent_res.confidence,
            }
        )

        is_neg_msg = sent_res.sentiment in _NEGATIVE_FAMILY
        if is_neg_msg:
            neg_count += 1
            if first_neg_at is None:
                first_neg_at = current

        if resolved or sent_res.sentiment == "positive":
            is_resolved = 1
        else:
            is_resolved = 0

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sentiment_sessions (
                    session_id, first_negative_at, negative_count, resolved, escalated, last_message_at, history_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    first_negative_at = excluded.first_negative_at,
                    negative_count = excluded.negative_count,
                    resolved = excluded.resolved,
                    last_message_at = excluded.last_message_at,
                    history_json = excluded.history_json
                """,
                (
                    session_id,
                    to_iso(first_neg_at) if first_neg_at else None,
                    neg_count,
                    is_resolved,
                    int(row["escalated"]) if row else 0,
                    to_iso(current),
                    json.dumps(history, ensure_ascii=False),
                ),
            )

        tone_used, adapted = adapt_response_tone(policy_answer, sent_res.sentiment, language=language)
        summary = self._build_masked_summary(history)

        # Evaluate escalation conditions
        cal_rules = self._calendar_rules()
        in_hours = is_business_time(current, cal_rules)
        after_hours = not in_hours

        escalated = False
        reason = ""
        condition = ""

        if sent_res.high_risk_triggers:
            escalated = True
            condition = f"high_risk_issue:{','.join(sent_res.high_risk_triggers)}"
            reason = f"High-risk issue detected ({', '.join(sent_res.high_risk_triggers)})"
        elif (
            first_neg_at is not None
            and not is_resolved
            and (current - first_neg_at) > timedelta(minutes=self.config.sentiment.unresolved_escalation_minutes)
        ):
            escalated = True
            condition = "unresolved_negative_over_15m"
            reason = (
                f"Negative conversation unresolved for more than "
                f"{self.config.sentiment.unresolved_escalation_minutes} minutes"
            )
        elif neg_count >= self.config.sentiment.repeated_negative_threshold and is_neg_msg:
            escalated = True
            condition = "repeated_negative_messages"
            reason = f"Repeated negative messages ({neg_count} negative turns)"

        is_complaint = is_neg_msg or bool(sent_res.high_risk_triggers)
        is_urgent_complaint = (sent_res.sentiment == "urgent") or bool(sent_res.high_risk_triggers)

        queue = "bot_active"
        scheduled_dt: Optional[datetime] = None
        if after_hours and is_complaint:
            if is_urgent_complaint:
                queue = "on_call_queue"
                scheduled_dt = current
                if not escalated:
                    escalated = True
                    condition = "after_hours_urgent_complaint"
                    reason = "Urgent after-hours complaint routed to on-call queue"
            else:
                queue = "next_working_day_queue"
                scheduled_dt = _next_business_opening(current, cal_rules)
        elif escalated:
            queue = "live_escalation_queue"
            scheduled_dt = current

        esc_id: Optional[str] = None
        if escalated:
            esc_id = self._record_escalation(
                session_id=session_id,
                reason=reason,
                activated_condition=condition,
                queue=queue,
                scheduled_for=scheduled_dt,
                summary=summary,
                actor=actor,
                now=current,
            )

        return ToneAndEscalationResult(
            sentiment=sent_res,
            tone_used=tone_used,
            adapted_response=adapted,
            escalated=escalated,
            escalation_id=esc_id,
            escalation_reason=reason,
            activated_condition=condition,
            queue=queue,
            scheduled_for=to_iso(scheduled_dt) if scheduled_dt else None,
            conversation_summary=summary,
            after_hours=after_hours,
        )

    def check_time_escalations(
        self,
        *,
        now: Optional[datetime] = None,
        actor: ActorContext = ActorContext(user_id="escalation_monitor", role="system"),
    ) -> List[Dict[str, Any]]:
        """Auto-escalate negative conversations unresolved for more than 15 minutes."""
        current = now or self.now_fn()
        limit_min = self.config.sentiment.unresolved_escalation_minutes
        cal_rules = self._calendar_rules()
        in_hours = is_business_time(current, cal_rules)

        triggered: List[Dict[str, Any]] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sentiment_sessions WHERE resolved = 0 AND escalated = 0 AND first_negative_at IS NOT NULL"
            ).fetchall()

        for row in rows:
            first_neg = from_iso(row["first_negative_at"])
            if (current - first_neg) > timedelta(minutes=limit_min):
                history = json.loads(row["history_json"])
                summary = self._build_masked_summary(history)
                queue = "live_escalation_queue" if in_hours else "on_call_queue"
                reason = f"Negative conversation unresolved for more than {limit_min} minutes"
                esc_id = self._record_escalation(
                    session_id=row["session_id"],
                    reason=reason,
                    activated_condition="unresolved_negative_over_15m",
                    queue=queue,
                    scheduled_for=current,
                    summary=summary,
                    actor=actor,
                    now=current,
                )
                triggered.append(
                    {
                        "escalation_id": esc_id,
                        "session_id": row["session_id"],
                        "reason": reason,
                        "activated_condition": "unresolved_negative_over_15m",
                        "queue": queue,
                        "conversation_summary": summary,
                    }
                )
        return triggered

    def list_escalations(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM escalations ORDER BY timestamp DESC").fetchall()
        return [dict(r) for r in rows]
