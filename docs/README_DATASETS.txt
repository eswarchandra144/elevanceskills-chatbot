Datasets used in the Real-time Gen AI Customer Service Chatbot internship project:

1. dataset.csv
   - Baseline 76-row customer service FAQ dataset from the training repository (GEN---AI-course/customer_service_chatbot_LLM).
   - Used for Task 1 FAISS indexing, incremental hashing, duplicate checks, and quality-gate evaluation.

2. policies.json
   - Original metadata-tagged product guides, policies (current, expired, future-dated, India regional, and restricted access), and troubleshooting docs.
   - Used in Task 4 (temporal, access-controlled, and conflict-resolving RAG) and Task 6 (multilingual retrieval).

3. kb_eval_suite.json
   - Golden evaluation benchmark (in-domain Q&A and out-of-domain refusal checks) used by the Task 1 pre-activation quality gate.

4. sample_invoice.png
   - Sample synthetic invoice image for testing Task 2 OCR extraction (order ID, date, amount, product, and error code) and evidence cross-checking.
