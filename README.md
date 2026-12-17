# Customer service chatbot

This project extends the `customer_service_chatbot_LLM` training app (`src/main.py`, `src/langchain_helper.py`, and `dataset/dataset.csv`) with six production features. It keeps the Streamlit and FAISS workflow from the course and adds optional Gemini (`google-genai`) support when `GOOGLE_API_KEY` is configured, while running locally with no external API key.

## Project links

- Live Streamlit app: https://elevanceskills-chatbot-pbgddrswmf5hzr9pivmudx.streamlit.app/
- Source code and tests: https://github.com/eswarchandra144/elevanceskills-chatbot
- Public datasets folder: https://drive.google.com/drive/folders/1kOD5Y73Ndh3XtsPPNLQY-GJv5spVOjmj
- Demo walkthrough video (`1920x1080` MP4, `04:03`): [demo/elevanceskills_chatbot_demo.mp4](demo/elevanceskills_chatbot_demo.mp4)

## Features built on the training project

### Task 1: Knowledge base update, monitoring, and rollback pipeline
`src/kb_pipeline.py`, `src/security.py`, and `src/monitoring.py` manage incremental ingestion over `dataset/` using SHA-256 content hashes stored in `kb_store/pipeline_state.db`. Unchanged files are skipped, exact duplicate files and near-duplicate Q&A entries (`rapidfuzz`) are filtered, and empty, unsupported, corrupted, or prompt-injected files are copied into `kb_store/quarantine/`.

Each update builds an immutable FAISS snapshot under `kb_store/versions/` and runs accuracy, grounding, and out-of-domain refusal checks against `config/kb_eval_suite.json` before activation. Updates that reduce quality are rejected. Approved updates wait for the configured maintenance window, failed runs retry at 15, 30, and 60 minutes (`APScheduler` plus deterministic scheduler ticks), and unhealthy updates roll back automatically if health checks fail within five minutes. Role-based access control (`customer`, `support_agent`, `kb_editor`, `admin`), prompt-injection checks, sensitive-data masking, and latency/failure/confidence/escalation metrics are logged in `kb_store/monitoring.db`.

### Task 2: Multimodal support and OCR verification
`src/multimodal_ocr.py` handles screenshots, invoices, digital and scanned PDFs (`pymupdf`), and product images using `RapidOCR`, with optional Gemini vision support when `GOOGLE_API_KEY` is set. It extracts order IDs, dates, amounts, product details, and error codes without filling in missing values, compares them against the customer's message, and asks for a clearer upload or clarification on blurry images (`opencv` Laplacian variance) or mismatched values.

Unsafe files (disguised headers or active PDF scripts) and prompt injections hidden inside image pixels or file metadata are rejected. Personal and payment details are masked in logs, requests taking more than 30 seconds move to a background queue with customer notifications, and uploaded files are deleted from disk once the retention period expires.

### Task 3: Structured support ticket workflow and SLA routing
`src/ticket_workflow.py` turns unresolved conversations into structured tickets with customer, contact, order, product, issue, and evidence fields, asking for any missing mandatory details before creating a ticket. Priority (`P1` to `P4`) is scored from severity, sentiment, waiting time, customer impact, and SLA rules.

Tickets route by agent skill, availability, workload, and business hours (`on_call_queue` for after-hours `P1` urgencies, `after_hours_next_business_day`, or `unavailable_team_fallback` when teams are offline or full). SLA tracking excludes configured weekends and holidays, warns at 75% elapsed time, escalates on breach, and supports admin-only runtime SLA updates. Duplicate open tickets are linked rather than duplicated, related sub-issues are grouped, unrelated issues are split, and handoff summaries mask PII.

### Task 4: Metadata-aware and temporal policy RAG
`src/policy_rag.py` and `dataset/knowledge_docs/policies.json` extend the training FAQs with product guides, policies, and troubleshooting docs carrying version, product, region, access level, effective date, and expiry date metadata.

Queries filter out unauthorized restricted documents, ignore expired and future policies for current questions, and retrieve the policy active on a customer's specified historical date. When active documents conflict, the assistant picks the latest applicable version or asks for clarification on ties, attaches source citations to factual answers, refuses when evidence is missing, catches unsupported numeric or factual claims (`verify_response_claims`), and strips prompt-injection instructions embedded in documents.

### Task 5: Multilingual sentiment analysis and escalation
`src/sentiment_escalation.py` classifies current messages and conversation history across six states (`positive`, `neutral`, `negative`, `frustrated`, `urgent`, `sarcastic`) with confidence scores and adapts reply tone without altering policy facts.

Repeated negative messages, high-risk complaints (account compromise, duplicate payments, and legal threats, even when written calmly), and negative conversations unresolved past 15 minutes trigger escalation. Outside business hours, urgent complaints enter `on_call_queue` while normal complaints schedule for `next_working_day_queue`, and each escalation logs its reason, condition, and masked conversation summary.

### Task 6: Multilingual chat and session management
`src/multilingual_sessions.py` adds Spanish (`es`), Hindi and Romanized Hinglish (`hi`), and French (`fr`) alongside English, handling mixed-language turns, mid-chat language switching, spelling typos, transliteration, multi-request messages, and mid-conversation corrections while preserving names, order IDs, dates, and product codes.

Sessions retain at least 10 messages of context (`context_window_messages: 24`), isolate simultaneous customers by `(customer_id, session_id)`, ask for clarification when language or intent confidence is low, end active sessions after 30 minutes of inactivity, and restore the conversation summary if the customer returns within 24 hours (starting a fresh session after 24 hours).

## Setup and local testing

1. Create a Python 3.11 virtual environment and install dependencies:
   ```powershell
   uv venv .venv --python 3.11
   uv pip install --python .venv\Scripts\python.exe -r requirements.txt
   ```
2. Optional: Copy `.env.example` to `.env` and add `GOOGLE_API_KEY` to enable optional Gemini phrasing. Without a key, all six modules run locally offline.
3. Start the Streamlit app:
   ```powershell
   .venv\Scripts\streamlit.exe run src\main.py
   ```
4. Run all automated tests across Tasks 1 to 6:
   ```powershell
   .venv\Scripts\python.exe -m pytest tests -v
   ```
