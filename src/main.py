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
from src.multimodal_ocr import MultimodalProcessor  # noqa: E402
from src.security import ActorContext, UnauthorizedError  # noqa: E402

st.set_page_config(page_title="ElevanceSkills Customer Service Chatbot", page_icon="🤖", layout="wide")

pipeline: KnowledgeBasePipeline = get_pipeline()
multimodal = MultimodalProcessor(project_root=ROOT_DIR, monitoring=pipeline.monitoring)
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

tab_chat, tab_multimodal, tab_pipeline, tab_monitoring = st.tabs(
    ["💬 Chatbot", "📎 Multimodal & OCR", "⚙️ KB Pipeline & Rollback", "📊 Monitoring & Security"]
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
