"""Streamlit UI for the Customer Service Chatbot & Production KB Pipeline (Task 1)."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.kb_pipeline import KnowledgeBasePipeline  # noqa: E402
from src.langchain_helper import create_vector_db, get_pipeline, get_qa_chain  # noqa: E402
from src.monitoring import utc_now  # noqa: E402
from src.multilingual_ocr import MultimodalProcessor  # noqa: E402
from src.multilingual_sessions import MultilingualChatManager  # noqa: E402
from src.policy_rag import PolicyRAGAssistant, verify_response_claims  # noqa: E402
from src.security import ActorContext, UnauthorizedError  # noqa: E402
from src.sentiment_escalation import SentimentEscalationEngine  # noqa: E402
from src.ticket_workflow import TicketWorkflowManager  # noqa: E402

st.set_page_config(page_title="ElevanceSkills Customer Service Chatbot", page_icon="🤖", layout="wide")

pipeline: KnowledgeBasePipeline = get_pipeline()
multimodal = MultimodalProcessor(project_root=ROOT_DIR, monitoring=pipeline.monitoring)
ticket_mgr = TicketWorkflowManager(project_root=ROOT_DIR, monitoring=pipeline.monitoring)
policy_rag = PolicyRAGAssistant(project_root=ROOT_DIR, monitoring=pipeline.monitoring)
sentiment_engine = SentimentEscalationEngine(project_root=ROOT_DIR, monitoring=pipeline.monitoring)
multilingual_mgr = MultilingualChatManager(
    project_root=ROOT_DIR,
    monitoring=pipeline.monitoring,
    rag=policy_rag,
    sentiment_engine=sentiment_engine,
)
if pipeline.get_active_version_id() is None and (ROOT_DIR / "dataset" / "dataset.csv").exists():
    create_vector_db(force_activate=True)

st.title("CUSTOMER SERVICE CHATBOT 🤖")
st.caption("Built on the Nullclass/Training FAQ project — Production KB Update, Monitoring & Rollback Pipeline")

# Sidebar: Role / Access Control + System Status
with st.sidebar:
    st.header("Access & System Status")
    role = st.selectbox("Current Actor Role (RBAC)", ["customer", "support_agent", "kb_editor", "admin"], index=3)
    user_id = st.text_input("Actor User ID", value=f"{role}_user")
    actor = ActorContext(user_id=user_id.strip() or "anonymous", role=role)

    active_state = pipeline.get_active_state()
    st.metric("Active KB Version", active_state.get("active_version") or "None")
    if active_state.get("pending_version"):
        st.warning(f"Pending Maintenance Window: {active_state['pending_version']}")
    if active_state.get("health_watch_until"):
        st.info(f"5m Health Watch Until: {active_state['health_watch_until']}")

    api_status = "Gemini API Connected" if os.getenv("GOOGLE_API_KEY") else "Local Offline Mode (No API Key Needed)"
    st.caption(f"LLM Mode: {api_status}")
    st.caption(f"Maintenance Window (UTC): {pipeline.config.pipeline.maintenance_window.start_utc}–{pipeline.config.pipeline.maintenance_window.end_utc}")

    if st.button("Create / Sync Knowledgebase"):
        try:
            res = pipeline.run_update(actor=actor, now=utc_now(), force_activate=False)
            st.success(f"Status: {res.status} ({res.version_id or 'no new version'})")
        except UnauthorizedError as exc:
            st.error(f"Access Denied (403): {exc}")

tab_chat, tab_multilingual, tab_rag, tab_multimodal, tab_tickets, tab_pipeline, tab_monitoring = st.tabs(
    ["💬 Chatbot", "🌐 Multilingual & Sentiment", "📚 Policy & Temporal RAG", "📎 Multimodal & OCR", "🎫 Support Tickets & SLA", "⚙️ KB Pipeline & Rollback", "📊 Monitoring & Security"]
)

with tab_chat:
    col1, col2 = st.columns([3, 1])
    with col1:
        question = st.text_input("Question:", placeholder="Ask about courses, EMI, internships, Power BI, SQL, refunds...")
    with col2:
        sim_outage = st.checkbox("Simulate Service Outage", value=False)

    if question:
        qa_chain = get_qa_chain(actor=actor, simulate_service_error=sim_outage)
        response = qa_chain(question)

        st.subheader("Answer")
        if response.get("blocked"):
            st.error(response["result"])
        elif response.get("escalated"):
            st.warning(response["result"])
        else:
            st.write(response["result"])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Confidence", f"{response.get('confidence', 0.0):.2f}")
        c2.metric("Grounding", f"{response.get('grounding_score', 0.0):.2f}")
        c3.metric("KB Version", response.get("kb_version", "none"))
        c4.metric("Escalated", "Yes" if response.get("escalated") else "No")

        st.caption(f"Logged (Masked) Query: `{response.get('masked_query', '')}`")
        if response.get("escalation_reason"):
            st.caption(f"Escalation Reason: `{response['escalation_reason']}`")

        sources = response.get("source_documents", [])
        if sources:
            with st.expander("Source Citations"):
                st.dataframe(pd.DataFrame(sources), use_container_width=True)

with tab_multilingual:
    st.subheader("Multilingual Assistant (EN / ES / HI / FR), Sentiment & 24h Session Manager")
    ml_c1, ml_c2, ml_c3 = st.columns(3)
    with ml_c1:
        ml_customer_id = st.text_input("Customer ID (Session Isolation)", value="cust_eswar", key="ml_cust_id")
    with ml_c2:
        ml_offset_min = st.number_input("Simulated Time Offset (minutes)", min_value=0, max_value=3000, value=0, key="ml_offset")
    with ml_c3:
        ml_after_hours = st.checkbox("Simulate After-Hours (22:30 UTC)", value=False, key="ml_after_hours")

    base_sim = datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc) if ml_after_hours else utc_now()
    sim_ts = base_sim + timedelta(minutes=int(ml_offset_min))

    ml_msg = st.text_area(
        "Message (English, Spanish, Hindi/Hinglish, French, or mixed-language)",
        placeholder="Examples: 'Hola, ¿cuál es la política de reembolso para mi pedido ORD-4821?' or 'Mera order ORD-4821 ka refund kab milega?'",
        key="ml_msg",
    )
    b1, b2, b3 = st.columns(3)
    with b1:
        send_ml = st.button("Send Multilingual Message")
    with b2:
        if st.button("Check >15m Unresolved Escalations"):
            escs = sentiment_engine.check_time_escalations(now=sim_ts, actor=actor)
            st.info(f"Triggered {len(escs)} time-based escalation(s).")
            if escs:
                st.json(escs)
    with b3:
        if st.button("Run 30m Session Expiry Sweep"):
            exp_sids = multilingual_mgr.expire_inactive_sessions(now=sim_ts)
            st.info(f"Expired {len(exp_sids)} inactive session(s).")

    if send_ml and ml_msg.strip():
        turn = multilingual_mgr.handle_message(
            customer_id=ml_customer_id.strip() or "cust_guest",
            message=ml_msg,
            actor=actor,
            now=sim_ts,
        )
        if turn.escalated:
            st.error(turn.reply)
        elif turn.status == "clarification_requested":
            st.warning(turn.reply)
        else:
            st.success(turn.reply)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Language", f"{turn.detected_language} ({turn.language_confidence:.2f})")
        m2.metric("Sentiment", f"{turn.sentiment} ({turn.sentiment_confidence:.2f})")
        m3.metric("Session Action", turn.session_action)
        m4.metric("Context Msgs", turn.context_message_count)
        m5.metric("Escalated", "Yes" if turn.escalated else "No")

        with st.expander("Preserved Entities & Normalized Query"):
            st.json(
                {
                    "session_id": turn.session_id,
                    "detected_languages": turn.detected_languages,
                    "language_switched": turn.language_switched,
                    "normalized_query": turn.normalized_query,
                    "preserved_entities": turn.preserved_entities,
                    "restored_summary": turn.restored_summary,
                }
            )

    escalations = sentiment_engine.list_escalations()
    if escalations:
        st.markdown("**Recorded Escalations (Reason, Condition & Masked Summary)**")
        st.dataframe(pd.DataFrame(escalations), width="stretch")

with tab_rag:
    st.subheader("Metadata-Aware, Temporal & Policy-Gated RAG Assistant")
    rag_c1, rag_c2, rag_c3 = st.columns([3, 1, 1])
    with rag_c1:
        rag_query = st.text_input(
            "Ask a product, policy, FAQ, or troubleshooting question",
            placeholder="Examples: 'What is the current refund policy?' or 'What was the refund policy on 2025-03-10?'",
            key="rag_query",
        )
    with rag_c2:
        rag_region = st.selectbox("Region Filter", ["(Auto)", "global", "IN", "US", "EU"])
    with rag_c3:
        rag_as_of = st.text_input("Optional Historical Date (YYYY-MM-DD)", value="", key="rag_as_of")

    if st.button("Ask Policy RAG Assistant") and rag_query:
        rag_res = policy_rag.answer_question(
            rag_query,
            actor=actor,
            region=None if rag_region == "(Auto)" else rag_region,
            as_of_date=rag_as_of.strip() or None,
            now=utc_now(),
        )
        if rag_res.status == "answered":
            st.success(rag_res.answer)
        elif rag_res.status == "ambiguous_clarification":
            st.warning(rag_res.answer)
        else:
            st.error(rag_res.answer)

        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric("Status", rag_res.status)
        rc2.metric("Reference Date", rag_res.reference_date)
        rc3.metric("Confidence", f"{rag_res.confidence:.2f}")
        rc4.metric("Historical Query", "Yes" if rag_res.is_historical_query else "No")

        if rag_res.citations:
            st.markdown("**Source Citations & Metadata**")
            st.dataframe(pd.DataFrame(rag_res.citations), width="stretch")
        if rag_res.superseded_versions:
            with st.expander("Superseded / Older Applicable Policies"):
                st.dataframe(pd.DataFrame(rag_res.superseded_versions), width="stretch")

        with st.expander("Unsupported Claim Verifier"):
            st.json(
                {
                    "supported": rag_res.claim_verification.supported if rag_res.claim_verification else True,
                    "grounding_score": rag_res.claim_verification.grounding_score if rag_res.claim_verification else 1.0,
                    "unsupported_claims": rag_res.claim_verification.unsupported_claims if rag_res.claim_verification else [],
                }
            )

with tab_multimodal:
    st.subheader("Multimodal Invoice, Screenshot, PDF & Product Image Support")
    mm_message = st.text_area(
        "Customer Message",
        placeholder="Example: My order ORD-4821 on 2026-11-20 for $149.00 for AI Bootcamp Pro showed ERR-502.",
    )
    mm_col1, mm_col2 = st.columns([2, 1])
    with mm_col1:
        mm_file = st.file_uploader(
            "Upload Screenshot, Invoice, PDF, or Product Image",
            type=None,
            key="mm_uploader",
        )
    with mm_col2:
        sim_slow = st.checkbox("Simulate >30s Processing Delay", value=False)
        sim_expired = st.button("Run Retention Cleanup (+25h)")
        if sim_expired:
            purged = multimodal.purge_expired_uploads(now=utc_now() + timedelta(hours=25))
            st.info(f"Retention cleanup deleted {len(purged)} expired file(s).")

    if st.button("Analyze Message & Attachment"):
        result = multimodal.analyze_submission(
            message=mm_message,
            filename=mm_file.name if mm_file else None,
            raw_bytes=mm_file.getvalue() if mm_file else None,
            actor=actor,
            now=utc_now(),
            simulated_elapsed_seconds=35.0 if sim_slow else None,
        )
        if result.status == "verified":
            st.success(result.response_text)
        elif result.status in {"needs_clarification", "needs_clearer_file", "queued_background"}:
            st.warning(result.response_text)
        else:
            st.error(result.response_text)

        st.json(result.to_dict())

    mm_jobs = multimodal.list_jobs()
    if mm_jobs:
        st.markdown("**Background Queue (>30s Requests)**")
        st.dataframe(pd.DataFrame(mm_jobs), use_container_width=True)
        queued_ids = [j["job_id"] for j in mm_jobs if j["status"] == "queued"]
        if queued_ids and st.button("Process Next Queued Job"):
            done = multimodal.process_queued_job(queued_ids[0], now=utc_now())
            st.success(done.notification)
            st.json(done.to_dict())

with tab_tickets:
    st.subheader("Unresolved Conversation → Structured Support Tickets & SLA Routing")
    t_col1, t_col2 = st.columns([2, 1])
    with t_col1:
        conv_text = st.text_area(
            "Unresolved Conversation Text",
            placeholder="Example: My name is Eswar Chandra, email eswar@example.com. 1) My invoice ORD-4821 for Python was double charged INR 1499. 2) Separately, I cannot install Power BI on Mac.",
            height=120,
        )
    with t_col2:
        wait_mins = st.number_input("Waiting Time (minutes)", min_value=0, max_value=1000, value=15)
        impact_lvl = st.selectbox("Customer Impact", ["single_user", "blocked_deadline", "financial_loss", "multi_user", "enterprise"])
        t_time_mode = st.radio(
            "Ticket Timestamp Mode",
            ["Inside Business Hours (Mon 10:00 UTC)", "After Hours (Mon 22:00 UTC)", "Current UTC Time"],
            key="t_time_mode",
        )
        if t_time_mode.startswith("Inside"):
            t_now = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
        elif t_time_mode.startswith("After"):
            t_now = datetime(2026, 11, 30, 22, 0, tzinfo=timezone.utc)
        else:
            t_now = utc_now()

    if st.button("Convert to Support Ticket(s)"):
        t_res = ticket_mgr.create_tickets_from_conversation(
            conv_text,
            waiting_minutes=float(wait_mins),
            customer_impact=impact_lvl,
            actor=actor,
            now=t_now,
        )
        if t_res.status == "needs_missing_info":
            st.warning(t_res.clarification_prompt)
        elif t_res.status == "duplicate_detected":
            st.info(f"Duplicate detected — linked to existing ticket {t_res.duplicate_of}")
        else:
            st.success(f"Ticket workflow status: {t_res.status} (grouped={t_res.grouped_count}, tickets={len(t_res.tickets)})")
        st.json({"status": t_res.status, "missing_fields": t_res.missing_fields, "tickets": t_res.tickets})

    st.divider()
    sla_c1, sla_c2 = st.columns(2)
    with sla_c1:
        st.markdown("**Runtime SLA Rules & Evaluation**")
        cur_rules = ticket_mgr.get_sla_rules()
        new_p2 = st.number_input("Runtime P2 SLA (business minutes)", min_value=15, max_value=2880, value=int(cur_rules.priority_sla_minutes.get("P2", 240)))
        new_holiday = st.text_input("Holidays (comma-separated YYYY-MM-DD)", value=",".join(cur_rules.holidays))
        if st.button("Apply Runtime SLA Rules"):
            try:
                hols = [h.strip() for h in new_holiday.split(",") if h.strip()]
                updated_r = ticket_mgr.update_sla_rules(
                    {"priority_sla_minutes": {"P2": int(new_p2)}, "holidays": hols},
                    actor=actor,
                    now=utc_now(),
                )
                st.success(f"Updated runtime SLA: P2={updated_r.priority_sla_minutes['P2']}m, holidays={updated_r.holidays}")
            except UnauthorizedError as exc:
                st.error(f"Access Denied (403): {exc}")
        if st.button("Simulate +200 Business Minutes SLA Check"):
            evals = ticket_mgr.evaluate_open_tickets_sla(now=t_now + timedelta(minutes=200))
            st.dataframe(pd.DataFrame(evals), use_container_width=True)

    with sla_c2:
        st.markdown("**Support Agents & Workload**")
        st.dataframe(pd.DataFrame(ticket_mgr.list_agents()), use_container_width=True)

    all_tickets = ticket_mgr.list_tickets()
    if all_tickets:
        st.markdown("**Tickets & Masked Handoff Summaries**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ticket_id": t["ticket_id"],
                        "priority": t["priority"],
                        "score": t["priority_score"],
                        "status": t["status"],
                        "agent": t["assigned_agent_id"],
                        "queue": t["routing_queue"],
                        "sla_status": t["sla_status"],
                        "dups": t["duplicate_count"],
                        "handoff_summary": t["handoff_summary"],
                    }
                    for t in all_tickets
                ]
            ),
            use_container_width=True,
        )

with tab_pipeline:
    st.subheader("1. Upload Document to Knowledge Base (`dataset/`)")
    uploaded = st.file_uploader(
        "Upload CSV, TXT, MD, JSON, PDF, or DOCX",
        type=None,
        help="Invalid formats, corrupted files, or prompt-injected files are automatically quarantined.",
    )
    if uploaded is not None and st.button("Save Upload to dataset/"):
        target_path = ROOT_DIR / "dataset" / uploaded.name
        target_path.write_bytes(uploaded.getvalue())
        st.success(f"Saved {uploaded.name} to dataset/. Run an update below to process it.")

    st.divider()
    st.subheader("2. Run Update & Simulate Production Controls")
    c_left, c_right = st.columns(2)
    with c_left:
        sim_window = st.radio(
            "Simulated Time Mode",
            ["Inside Maintenance Window (02:00 UTC)", "Outside Maintenance Window (14:00 UTC)", "Current UTC Time"],
        )
        outage_mode = st.checkbox("Simulate Update Failure / Outage (triggers 15/30/60m retry)", value=False)
        force_act = st.checkbox("Admin Emergency Override (bypass maintenance window)", value=False)

        if sim_window.startswith("Inside"):
            sim_now = datetime.now(timezone.utc).replace(hour=2, minute=0, second=0, microsecond=0)
        elif sim_window.startswith("Outside"):
            sim_now = datetime.now(timezone.utc).replace(hour=14, minute=0, second=0, microsecond=0)
        else:
            sim_now = utc_now()

        if st.button("Run Incremental KB Update"):
            try:
                res = pipeline.run_update(
                    actor=actor,
                    now=sim_now,
                    simulate_outage=outage_mode,
                    force_activate=force_act,
                )
                st.json(
                    {
                        "status": res.status,
                        "version_id": res.version_id,
                        "processed_files": res.processed_files,
                        "skipped_unchanged_files": res.skipped_unchanged_files,
                        "duplicate_files": res.duplicate_files,
                        "duplicate_chunks_count": res.duplicate_chunks_count,
                        "quarantined_files": res.quarantined_files,
                        "next_retry_at": res.next_retry_at,
                        "message": res.message,
                    }
                )
                if res.quality_report:
                    st.write("Quality Gate:", res.quality_report.to_dict())
            except UnauthorizedError as exc:
                st.error(f"Access Denied (403): {exc}")

    with c_right:
        st.markdown("**Post-Activation 5-Min Health Check & Scheduler Controls**")
        if st.button("Simulate Failed Health Check Within 5 Min (Auto-Rollback)"):
            act_str = pipeline.get_active_state().get("activated_at")
            check_time = (
                datetime.fromisoformat(act_str) + timedelta(minutes=2)
                if act_str
                else utc_now()
            )
            res_hc = pipeline.check_health_and_maybe_rollback(now=check_time, simulated_probe_ok=False)
            if res_hc:
                st.warning(f"Health Check Healthy={res_hc.healthy} | Reasons={res_hc.reasons} | Active Version={pipeline.get_active_version_id()}")
            else:
                st.info("No active version currently inside a 5-minute health watch window.")

        if st.button("Manual Rollback to Previous Version"):
            try:
                rolled = pipeline.rollback(actor=actor, now=utc_now(), reason="manual_ui_rollback")
                st.success(f"Rolled back active KB to {rolled}")
            except (UnauthorizedError, ValueError) as exc:
                st.error(str(exc))

    st.divider()
    st.subheader("3. Versions, Quarantine & Retry Jobs")
    v_col, q_col = st.columns(2)
    with v_col:
        st.markdown("**KB Versions**")
        versions = pipeline.list_versions()
        if versions:
            rows = [
                {
                    "version": v["version_id"],
                    "status": v["status"],
                    "chunks": v["chunk_count"],
                    "accuracy": v["quality_report"].get("accuracy"),
                    "grounding": v["quality_report"].get("grounding"),
                    "created_at": v["created_at"],
                }
                for v in versions
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
    with q_col:
        st.markdown("**Quarantined Files**")
        try:
            q_items = pipeline.list_quarantine(actor=actor)
            if q_items:
                st.dataframe(pd.DataFrame(q_items), use_container_width=True)
            else:
                st.caption("No quarantined files.")
        except UnauthorizedError as exc:
            st.warning(f"Restricted: {exc}")

    jobs = pipeline.list_update_jobs()
    if jobs:
        st.markdown("**Scheduled / Retry Jobs (15m → 30m → 60m)**")
        st.dataframe(pd.DataFrame(jobs), use_container_width=True)

with tab_monitoring:
    try:
        pipeline.access.require_permission(actor, "monitoring:read")
        metrics = pipeline.monitoring.get_metrics()
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Requests", metrics["total_requests"])
        m2.metric("Avg Latency (ms)", metrics["avg_latency_ms"])
        m3.metric("Failures", metrics["failure_count"])
        m4.metric("Avg Confidence", metrics["avg_confidence"])
        m5.metric("Escalations", metrics["escalation_count"])
        m6.metric("Injections / Unauth", f"{metrics['blocked_injection_count']} / {metrics['unauthorized_attempts']}")

        st.subheader("Recent Masked Query Telemetry")
        q_events = pipeline.monitoring.get_recent_query_events(limit=30)
        if q_events:
            st.dataframe(pd.DataFrame(q_events), use_container_width=True)
        else:
            st.caption("No query telemetry logged yet.")

        st.subheader("Audit & Security Events")
        a_events = pipeline.monitoring.get_recent_audit_events(limit=30)
        if a_events:
            st.dataframe(pd.DataFrame(a_events), use_container_width=True)
        else:
            st.caption("No audit events logged yet.")
    except UnauthorizedError as exc:
        st.error(f"Monitoring access restricted for role '{actor.role}': {exc}")
