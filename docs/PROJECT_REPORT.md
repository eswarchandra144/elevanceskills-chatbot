# Project report: Real-time Gen AI customer service chatbot

## 1. Project overview
This project extends the `customer_service_chatbot_LLM` training application into a multi-module customer service system built on top of the original 76-row FAQ dataset (`dataset/dataset.csv`), FAISS retrieval, and the Streamlit interface (`src/main.py` and `src/langchain_helper.py`). All six internship tasks run locally without requiring paid API keys, while keeping optional Gemini integration (`google-genai`) available through `GOOGLE_API_KEY` in `.env` as covered in the course's Gemini modules.

- Live app URL: https://elevanceskills-chatbot-pbgddrswmf5hzr9pivmudx.streamlit.app/
- GitHub repository: https://github.com/eswarchandra144/elevanceskills-chatbot
- Public datasets folder: https://drive.google.com/drive/folders/1kOD5Y73Ndh3XtsPPNLQY-GJv5spVOjmj

## 2. Architecture and implemented tasks

### Task 1: Knowledge base update, quality gate, and rollback pipeline
Modules: `src/kb_pipeline.py`, `src/security.py`, `src/monitoring.py`, `config/pipeline_config.yaml`, `config/kb_eval_suite.json`

The pipeline tracks SHA-256 content hashes in SQLite (`kb_store/pipeline_state.db`) so update runs only process new or modified documents across CSV, TXT, MD, JSON, PDF, and DOCX inputs. It catches file-level duplicates and near-duplicate Q&A entries (`rapidfuzz` at a 0.95 threshold) and moves empty, corrupted, schema-invalid, oversized, unsupported, or prompt-injected files into `kb_store/quarantine/`.

Every candidate update builds a self-contained versioned FAISS index under `kb_store/versions/` and runs accuracy, grounding, and out-of-domain refusal checks against `config/kb_eval_suite.json` before activation. Updates that degrade accuracy or grounding are rejected without touching production. Approved updates queue outside the configured maintenance window (`01:00` to `04:00 UTC`), transient outages schedule retries at 15, 30, and 60 minutes (`APScheduler` and deterministic scheduler ticks), and unhealthy activations roll back automatically if health checks fail within five minutes. Role-based access control (`customer`, `support_agent`, `kb_editor`, `admin`), prompt-injection defense, sensitive-data masking (emails, phone numbers, card numbers, government IDs, and API keys), and latency/failure/confidence/escalation telemetry are persisted in `kb_store/monitoring.db`.

### Task 2: Multimodal evidence verification and OCR
Module: `src/multimodal_ocr.py`

The multimodal analyzer inspects customer messages alongside screenshots, invoices, digital or scanned PDFs (`pymupdf`), and product images using `RapidOCR`. It extracts order IDs, dates, amounts, product names, and error codes without guessing missing fields, compares extracted fields with the customer's message, and asks for clarification when values conflict. Image quality checks (`opencv-python-headless`) measure Laplacian variance, resolution, brightness spread, and OCR confidence to request clearer uploads when images are blurred or unreadable.

Before OCR runs, magic-byte validation blocks disguised executables, HTML scripts, and PDFs with active scripts (`/JS`, `/JavaScript`, `/Launch`, `/OpenAction`), and prompt-injection scans check both pixel OCR text and PNG/EXIF metadata. Personal and payment fields are masked in logs, requests taking over 30 seconds move to a persistent background queue (`multimodal_jobs`) with customer notifications, and uploaded files are deleted from disk once the 24-hour retention period expires.

### Task 3: Structured support ticket workflow and SLA routing
Module: `src/ticket_workflow.py`

Unresolved conversations convert into structured support tickets containing customer name, contact details, order IDs, product details, issue category, evidence, and masked handoff summaries. Missing mandatory fields trigger a clarification prompt before ticket creation. Priority (`P1` to `P4`, 0 to 100 score) combines severity, sentiment, wait time, customer impact, and SLA rules.

Tickets route based on agent skills, availability, current ticket load, and business hours (`09:00` to `18:00 UTC`). During business hours, regular specialized agents take lowest-utilization assignment, falling back to general support or `unavailable_team_fallback` when teams are offline or full. Outside business hours, urgent `P1` tickets route to `on_call_queue` and normal requests park in `after_hours_next_business_day`. SLA calculations exclude configured weekends and holidays, emit a 75% warning, auto-escalate on breach, and allow admin-only runtime SLA rule changes that immediately recalculate open tickets. Duplicate open requests link to the existing ticket, related sub-issues group together, and unrelated issues split into separate tickets.

### Task 4: Metadata-aware and temporal policy RAG
Modules: `src/policy_rag.py`, `dataset/knowledge_docs/policies.json`

The assistant indexes `dataset/dataset.csv` alongside product guides, policies, and troubleshooting guides tagged with `version`, `product`, `region`, `access_level`, `effective_date`, and `expiry_date`. Restricted internal policies are hidden from unauthorized roles (`unauthorized_refusal`). For current questions, expired and future-dated policies are excluded; for historical questions, only policies active on the customer's specified date are considered.

When active documents conflict, version precedence, effective date, and regional/product specificity select the latest applicable policy, or the bot asks for clarification on equal-rank ties. Every factual reply includes inline and structured source citations, missing evidence triggers a refusal, `verify_response_claims` catches unsupported numbers or claims, and embedded prompt-injection text inside documents is stripped before retrieval.

### Task 5: Multilingual sentiment analysis and escalation
Module: `src/sentiment_escalation.py`

Each incoming message and conversation history is classified across `positive`, `neutral`, `negative`, `frustrated`, `urgent`, and `sarcastic` (including praise-plus-failure contrast across English, Spanish, Hindi/Hinglish, and French) with confidence scores. Response tone adjusts to the user's state while preserving exact policy terms.

High-risk triggers (account compromise, duplicate payments, and legal threats, even when stated calmly), repeated negative turns, and negative conversations remaining unresolved past 15 minutes trigger escalation and record the reason, activated condition, queue, and masked summary. Urgent after-hours complaints enter `on_call_queue`, while normal after-hours complaints schedule for `next_working_day_queue`.

### Task 6: Multilingual chat and 24-hour session lifecycle
Module: `src/multilingual_sessions.py`

The chat manager supports English plus Spanish (`es`), Hindi and transliterated Hinglish (`hi`), and French (`fr`), handling code-switching, mid-conversation language switches, spelling typos, transliterated terms, multi-request prompts, and mid-chat corrections (excluding negated old IDs) while preserving customer names, order IDs, dates, and product codes.

Sessions retain up to 24 recent messages (at least 10 messages of context), isolate simultaneous customers by `(customer_id, session_id)`, ask for clarification on low language or intent confidence or ambiguous follow-ups, expire after 30 minutes of inactivity, and restore the saved summary if the customer returns within 24 hours (or start a fresh session after 24 hours).

## 3. Verification summary
All 37 automated tests pass across the completed codebase (`pytest tests -v` covering `tests/test_task1_kb_pipeline.py` through `tests/test_task6_multilingual.py`), `src/main.py` imports cleanly, and the live Streamlit deployment at https://elevanceskills-chatbot-pbgddrswmf5hzr9pivmudx.streamlit.app/ boots and serves all seven application tabs without authentication.
