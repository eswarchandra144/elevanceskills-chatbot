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
