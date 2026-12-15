"""End-to-end automated tests for Task 6: Multilingual Support, Entity Preservation & Session Lifecycle."""

from __future__ import annotations

import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.multilingual_sessions import MultilingualChatManager, detect_language, normalize_multilingual_query  # noqa: E402

NOW = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)


def _make_manager(tmp_path: Path, now_dt: datetime = NOW) -> MultilingualChatManager:
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    (tmp_path / "dataset" / "knowledge_docs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT_DIR / "config" / "pipeline_config.yaml", tmp_path / "config" / "pipeline_config.yaml")
    shutil.copy2(ROOT_DIR / "dataset" / "dataset.csv", tmp_path / "dataset" / "dataset.csv")
    shutil.copy2(ROOT_DIR / "dataset" / "knowledge_docs" / "policies.json", tmp_path / "dataset" / "knowledge_docs" / "policies.json")
    return MultilingualChatManager(project_root=tmp_path, now_fn=lambda: now_dt)


def test_three_additional_languages_mixed_language_and_switching(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)

    # Spanish
    es_turn = mgr.handle_message(
        customer_id="cust_poly",
        message="Hola, ¿cuál es la política de reembolso para mi pedido ORD-4821?",
        now=NOW,
    )
    assert es_turn.detected_language == "es"
    assert es_turn.status == "answered"
    assert "14 days" in es_turn.reply
    assert "ORD-4821" in es_turn.preserved_entities["order_ids"]

    # Switch to mixed Hinglish/English in the same conversation
    hi_turn = mgr.handle_message(
        customer_id="cust_poly",
        session_id=es_turn.session_id,
        message="Mera virtual internship aur stipend ke liye kya policy hai on Mac?",
        now=NOW + timedelta(minutes=2),
    )
    assert hi_turn.detected_language == "hi"
    assert hi_turn.language_switched is True
    assert "hi" in hi_turn.detected_languages and "en" in hi_turn.detected_languages
    assert hi_turn.status == "answered"

    # Switch to French in the same conversation
    fr_turn = mgr.handle_message(
        customer_id="cust_poly",
        session_id=es_turn.session_id,
        message="Merci ! Quelle est la durée du cours et avez-vous un certificat ?",
        now=NOW + timedelta(minutes=4),
    )
    assert fr_turn.detected_language == "fr"
    assert fr_turn.language_switched is True
    assert fr_turn.status == "answered"


def test_entity_preservation_typos_transliteration_multiple_requests_and_corrections(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)

    # Preserves names, order IDs, dates, product codes despite spelling typos
    t1 = mgr.handle_message(
        customer_id="cust_ent",
        message="My name is Eswar Chandra, order ORD-4821 dated 2026-11-20 product SKU-PBI-202. What is the refnd polcy and do you have virtual intership?",
        now=NOW,
    )
    assert t1.status == "answered"
    assert "Eswar Chandra" in t1.preserved_entities["names"]
    assert "ORD-4821" in t1.preserved_entities["order_ids"]
    assert "2026-11-20" in t1.preserved_entities["dates"]
    assert "SKU-PBI-202" in t1.preserved_entities["product_codes"]
    assert "Eswar Chandra" in t1.reply
    assert "ORD-4821" in t1.reply
    assert "14 days" in t1.reply

    # Transliterated Hindi input preserved cleanly
    norm_hi = normalize_multilingual_query("Mera order ORD-7788 ka paisa wapas kab milega?")
    assert "ORD-7788" in norm_hi
    assert "refund" in norm_hi

    # User corrects order ID mid-conversation -> updated in session state
    t2 = mgr.handle_message(
        customer_id="cust_ent",
        session_id=t1.session_id,
        message="Sorry, I meant ORD-9999 not ORD-4821 for my refund.",
        now=NOW + timedelta(minutes=3),
    )
    assert t2.preserved_entities["order_ids"] == ["ORD-9999"]
    assert "ORD-9999" in t2.reply


def test_low_confidence_and_ambiguous_followup_clarification(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)

    # Unintelligible gibberish -> low language confidence clarification
    gib = mgr.handle_message(customer_id="cust_clar", message="xzqwk mnbv pqrts ???", now=NOW)
    assert gib.status == "clarification_requested"
    assert gib.language_confidence < mgr.config.multilingual.min_language_confidence

    # Vague ambiguous follow-up with no prior product/topic -> clarification requested
    vague = mgr.handle_message(customer_id="cust_vague", message="What about that?", now=NOW)
    assert vague.status == "clarification_requested"


def test_context_retention_over_10_messages_and_simultaneous_session_isolation(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)

    # Run 12 user turns for Customer A -> >= 10 messages retained in context
    sid_a = None
    for idx in range(12):
        res_a = mgr.handle_message(
            customer_id="cust_A",
            session_id=sid_a,
            message=f"My name is Maria Lopez, order ORD-1111. Question {idx + 1}: Do you provide any virtual internship?",
            now=NOW + timedelta(minutes=idx),
        )
        sid_a = res_a.session_id

    # Simultaneous Customer B at the exact same timestamp window with completely different entities
    res_b = mgr.handle_message(
        customer_id="cust_B",
        message="My name is Carlos Mendez, order ORD-2222. Do we have an EMI option?",
        now=NOW + timedelta(minutes=5),
    )

    assert res_a.context_message_count >= 10
    assert res_a.session_id != res_b.session_id
    assert res_a.preserved_entities["order_ids"] == ["ORD-1111"]
    assert res_b.preserved_entities["order_ids"] == ["ORD-2222"]
    assert "Carlos" not in str(mgr.get_session_messages(res_a.session_id, customer_id="cust_A"))
    assert "Maria" not in str(mgr.get_session_messages(res_b.session_id, customer_id="cust_B"))


def test_session_expiry_after_30m_and_24h_summary_restoration_vs_fresh_session(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)

    # Initial conversation at t0
    t1 = mgr.handle_message(
        customer_id="cust_life",
        message="My name is Anita Rao, order ORD-5501, code CS-101. What is the current refund policy?",
        now=NOW,
    )
    sid_1 = t1.session_id
    assert t1.session_action == "new_session"

    # Simulated 35 minutes of inactivity (> 30m) -> session expires
    expired = mgr.expire_inactive_sessions(now=NOW + timedelta(minutes=35))
    assert sid_1 in expired
    assert mgr.get_session(sid_1)["status"] == "expired_inactivity"

    # Customer returns after 4 hours (within 24h window) -> summary restored into new session
    t_within_24h = mgr.handle_message(
        customer_id="cust_life",
        message="Hola, necesito ayuda con mi reembolso.",
        now=NOW + timedelta(hours=4),
    )
    assert t_within_24h.session_id != sid_1
    assert t_within_24h.session_action == "restored_summary_within_24h"
    assert t_within_24h.restored_summary is not None
    assert "ORD-5501" in t_within_24h.restored_summary
    assert "ORD-5501" in t_within_24h.preserved_entities["order_ids"]

    # Customer returns 30 hours after last activity (> 24h) -> brand new clean session
    t_after_24h = mgr.handle_message(
        customer_id="cust_life",
        message="Do you provide any virtual internship?",
        now=NOW + timedelta(hours=35),
    )
    assert t_after_24h.session_action == "new_session_after_24h"
    assert t_after_24h.restored_summary is None
    assert t_after_24h.preserved_entities["order_ids"] == []
