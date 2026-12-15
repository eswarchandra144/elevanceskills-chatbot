# Real-Time Gen AI Customer Service Chatbot

An original production extension of the Nullclass / ElevanceSkills training FAQ chatbot (`customer_service_chatbot_LLM`), built cleanly on top of the baseline FAQ dataset (`dataset/dataset.csv`) with offline-first retrieval, security guardrails, multimodal verification, and automated evaluation suites.

## Implemented Capabilities

### Baseline + Task 1: Production Knowledge Base Update, Monitoring & Rollback Pipeline
- **Incremental Ingestion:** Processes only new or modified documents (`.csv`, `.txt`, `.md`, `.json`, `.pdf`, `.docx`) using SHA-256 content hashes in SQLite (`kb_store/pipeline_state.db`).
- **Duplicate Detection & Quarantine:** Detects duplicate files and near-duplicate records (`rapidfuzz`) and quarantines corrupted, empty, unsupported, schema-invalid, or prompt-injected documents under `kb_store/quarantine/`.
- **Immutable Versioning & Quality Gates:** Builds versioned FAISS indexes (`kb_store/versions/vXXXX/`), evaluates accuracy and grounding against `config/kb_eval_suite.json`, and rejects updates that degrade quality.
- **Maintenance Window, Retries & Auto-Rollback:** Activates approved updates during the configured maintenance window, schedules failed updates for retry after **15, 30, and 60 minutes** (`APScheduler` + deterministic scheduler tick), and rolls back automatically if health checks fail within **5 minutes** of activation.
- **Security & Telemetry:** Enforces role-based access control (`customer`, `support_agent`, `kb_editor`, `admin`), blocks prompt injections, masks PII/secrets (`mask_sensitive_data`), and logs latency, failures, confidence, and escalations in `kb_store/monitoring.db`.

### Task 2: Multimodal Support & OCR Evidence Verification
- **Multi-Format Analysis:** Processes customer messages alongside screenshots, invoices, PDFs (native text + scanned pages via `pymupdf`), and product images using `RapidOCR`.
- **Structured Field Extraction & Cross-Checking:** Extracts order IDs, dates, amounts, product details, and error codes without inventing missing fields, and flags conflicts or blurry/low-quality images.
- **File Security & PII Masking:** Validates magic bytes and blocks unsafe/active payloads as well as prompt-injection instructions hidden inside images or image metadata while masking PII/payment data in logs.
- **30-Second Background Queue & Retention Cleanup:** Offloads requests exceeding 30 seconds into a persistent background queue with customer notifications, and deletes uploaded files automatically after the configured retention period.

### Task 3: Structured Support Ticket Workflow, Routing & SLA Engine
- **Field Extraction & Clarification (`src/ticket_workflow.py`):** Extracts customer name, contact details, order IDs, products, issue summary, and evidence from unresolved conversations and prompts for missing mandatory details without inventing fields.
- **Priority & Skill/Workload Routing:** Computes `P1`–`P4` priority from severity, sentiment, waiting time, customer impact, and SLA rules, and routes tickets by agent skill, availability, workload balance, and business hours (including `on_call_queue`, `after_hours_next_business_day`, and `unavailable_team_fallback`).
- **Business-Calendar SLA & Runtime Updates:** Tracks business-minute SLAs excluding configured weekends and holidays, emits a warning at **75%** SLA consumption, auto-escalates on breach, and supports admin-only runtime SLA rule updates.
- **Deduplication, Grouping & Masked Handoff:** Groups related issues, separates unrelated issues into distinct tickets, detects duplicate open requests, and produces PII-masked handoff summaries.

### Task 4: Metadata-Aware, Temporal & Access-Controlled RAG Assistant
- **Metadata Indexing (`src/policy_rag.py` & `dataset/knowledge_docs/policies.json`):** Indexes product documents, FAQs, policies, and troubleshooting guides with `version`, `product`, `region`, `access_level`, `effective_date`, and `expiry_date`.
- **Temporal & Conflict Resolution:** Ignores future and expired policies for current questions, retrieves the active policy for customer-specified historical dates, and selects the latest applicable policy version when documents conflict (or asks for clarification when equally ranked policies conflict).
- **Citations, Refusal & Guardrails:** Enforces RBAC access filtering, includes mandatory inline + structured citations, refuses when evidence is missing, detects unsupported claims (`verify_response_claims`), and strips/ignores malicious instructions embedded documents.

### Task 5: Multilingual Sentiment Analysis & Escalation Engine
- **6-Class Multilingual Sentiment (`src/sentiment_escalation.py`):** Identifies `positive`, `neutral`, `negative`, `frustrated`, `urgent`, and `sarcastic` messages across English, Spanish, Hindi/Hinglish, and French using current text plus conversation history and generates confidence scores.
- **Policy-Preserving Tone & Escalation:** Adapts response tone without changing policy facts, triggers immediate escalation on repeated negative messages, high-risk issues (account compromise, duplicate payment, legal threats — even when phrased calmly), and unresolved negative conversations exceeding **15 minutes**.
- **After-Hours Queueing & Audit:** Routes urgent after-hours complaints to `on_call_queue` and normal complaints to `next_working_day_queue`, recording escalation reason, activated condition, and PII-masked conversation summary.

### Task 6: Multilingual Support & 24-Hour Session Management
- **3+ Additional Languages & Normalization (`src/multilingual_sessions.py`):** Supports English plus Spanish (`es`), Hindi/Hinglish (`hi`), and French (`fr`), handling code-switching, mid-chat language switching, spelling errors, transliterated inputs, multiple requests, and user corrections.
- **Entity Preservation & Session Lifecycle:** Preserves exact customer names, order IDs, dates, and product codes, retains >= 10 messages of context per isolated `(customer_id, session_id)`, requests clarification on low language/intent confidence, expires sessions after **30 minutes** of inactivity, and restores conversation summaries if the customer returns within **24 hours** (otherwise starts a fresh session).

## Setup & Local Execution

1. Create/activate the Python 3.11 virtual environment and install dependencies:
   ```powershell
   uv venv .venv --python 3.11
   uv pip install --python .venv\Scripts\python.exe -r requirements.txt
   ```
2. Optional: Copy `.env.example` to `.env` and add `GOOGLE_API_KEY` if you want Gemini phrasing; otherwise the app runs 100% locally without external API keys.
3. Run the Streamlit app:
   ```powershell
   .venv\Scripts\streamlit.exe run src\main.py
   ```
4. Run the automated test suites:
   ```powershell
   .venv\Scripts\python.exe -m pytest tests -v
   ```
