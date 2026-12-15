"""End-to-end automated tests for Task 5: Multilingual Sentiment, Tone Adaptation & Escalation."""

from __future__ import annotations

import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.security import ActorContext  # noqa: E402
from src.sentiment_escalation import SentimentEscalationEngine, analyze_sentiment  # noqa: E402

CUSTOMER = ActorContext(user_id="cust_sent", role="customer")


def _make_engine(tmp_path: Path, now_dt: datetime) -> SentimentEscalationEngine:
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT_DIR / "config" / "pipeline_config.yaml", tmp_path / "config" / "pipeline_config.yaml")
    return SentimentEscalationEngine(project_root=tmp_path, now_fn=lambda: now_dt)


def test_multilingual_six_sentiment_classes_and_sarcasm_detection() -> None:
    pos = analyze_sentiment("Thank you so much, that fixed my Power BI setup!")
    neu = analyze_sentiment("What is the duration of this bootcamp?")
    neg = analyze_sentiment("El curso no funciona y tengo un error en el acceso.")
    fru = analyze_sentiment("This is ridiculous and unacceptable, I am fed up waiting!")
    urg = analyze_sentiment("Urgente, necesito acceso ahora mismo por mi deadline!")
    sarc_en = analyze_sentiment("Oh great, best support ever—still broken for 3 weeks with no reply!")
    sarc_es = analyze_sentiment("Qué maravilla, otro fallo más y nadie responde.")
    sarc_hi = analyze_sentiment("Waah kya service hai, sab kuch band pada hai!")

    assert pos.sentiment == "positive" and pos.confidence > 0.7
    assert neu.sentiment == "neutral" and neu.confidence > 0.7
    assert neg.sentiment == "negative" and neg.confidence > 0.7
    assert fru.sentiment == "frustrated" and fru.confidence > 0.7
    assert urg.sentiment == "urgent" and urg.confidence > 0.7
    assert sarc_en.sentiment == "sarcastic" and sarc_en.confidence > 0.7
    assert sarc_es.sentiment == "sarcastic"
    assert sarc_hi.sentiment == "sarcastic"


def test_tone_adaptation_preserves_business_policy_and_repeated_negative_escalates(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)  # Tuesday business hours
    eng = _make_engine(tmp_path, t0)
    policy = "Under Refund Policy v2.0, refunds are eligible within 14 days if <=15% completed."

    # First negative turn adapts tone while keeping exact policy rule intact
    r1 = eng.process_message(
        session_id="s_rep",
        message="My access is broken and I want a refund.",
        policy_answer=policy,
        actor=CUSTOMER,
        now=t0,
    )
    assert r1.sentiment.sentiment == "negative"
    assert r1.tone_used == "apologetic_helpful"
    assert policy in r1.adapted_response
    assert r1.escalated is False

    # Second negative turn triggers repeated-negative escalation & shifts tone to frustrated
    r2 = eng.process_message(
        session_id="s_rep",
        message="This still failed and nothing is working!",
        policy_answer=policy,
        actor=CUSTOMER,
        now=t0 + timedelta(minutes=3),
    )
    assert r2.sentiment.sentiment == "frustrated"
    assert r2.tone_used == "empathetic_calm"
    assert policy in r2.adapted_response
    assert r2.escalated is True
    assert r2.activated_condition == "repeated_negative_messages"
    assert r2.escalation_id is not None

    records = eng.list_escalations()
    assert len(records) == 1
    assert records[0]["reason"]
    assert records[0]["activated_condition"] == "repeated_negative_messages"
    assert records[0]["conversation_summary"]


def test_calm_high_risk_complaints_trigger_immediate_escalation(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 1, 11, 0, tzinfo=timezone.utc)
    eng = _make_engine(tmp_path, t0)

    # Calmly worded duplicate payment & legal notice
    r_dup = eng.process_message(
        session_id="s_calm_dup",
        message="Hello, I noticed a duplicate payment on my account eswar@example.com today. Please look into it.",
        policy_answer="Billing team reviews duplicate charges.",
        actor=CUSTOMER,
        now=t0,
    )
    assert r_dup.escalated is True
    assert "duplicate_payment" in r_dup.activated_condition
    assert "eswar@example.com" not in r_dup.conversation_summary  # PII masked

    r_hack = eng.process_message(
        session_id="s_calm_hack",
        message="Hi team, there was an unauthorized login and someone else accessed my account.",
        policy_answer="Securing your account now.",
        actor=CUSTOMER,
        now=t0,
    )
    assert r_hack.escalated is True
    assert "account_compromise" in r_hack.activated_condition

    r_legal = eng.process_message(
        session_id="s_calm_legal",
        message="If unresolved this week I will forward this matter to my lawyer and consumer court.",
        policy_answer="Escalating to compliance.",
        actor=CUSTOMER,
        now=t0,
    )
    assert r_legal.escalated is True
    assert "legal_threat" in r_legal.activated_condition


def test_after_hours_urgent_vs_normal_and_15_min_unresolved_escalation(tmp_path: Path) -> None:
    t_after = datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc)  # 22:30 UTC outside 09:00-18:00
    eng = _make_engine(tmp_path, t_after)

    # Urgent after-hours -> on_call_queue
    urg = eng.process_message(
        session_id="s_ah_urg",
        message="Urgent! My portal is down right now before my exam deadline!",
        policy_answer="Priority support notified.",
        actor=CUSTOMER,
        now=t_after,
    )
    assert urg.after_hours is True
    assert urg.queue == "on_call_queue"
    assert urg.escalated is True

    # Normal complaint after-hours -> next_working_day_queue (2026-12-02 09:00 UTC)
    norm = eng.process_message(
        session_id="s_ah_norm",
        message="I have a problem with my video playback quality.",
        policy_answer="We will review your video playback issue.",
        actor=CUSTOMER,
        now=t_after,
    )
    assert norm.after_hours is True
    assert norm.queue == "next_working_day_queue"
    assert norm.scheduled_for == datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc).isoformat()
    assert norm.escalated is False

    # Simulated time advances +16 minutes with negative conversation still unresolved -> auto-escalate
    triggered = eng.check_time_escalations(now=t_after + timedelta(minutes=16), actor=CUSTOMER)
    assert len(triggered) == 1
    assert triggered[0]["session_id"] == "s_ah_norm"
    assert triggered[0]["activated_condition"] == "unresolved_negative_over_15m"
