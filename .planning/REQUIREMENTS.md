# PolicyPilot AI — Functional & Non-Functional Requirements

## 1. Official Public Statutory Corpus & Ingestion (Milestone 1)
- **REQ-01**: Fetch official public Government of India PDFs via `scripts/fetch_official_policies.py` into `data/policies/` (65 pages total across 7 documents):
  - `gfr2017_expenditure_rules.pdf` (`cga.nic.in` — GFR 2017 Chapters 2 & 12 + Appendix 1, 15 pages)
  - `gfr2017_procurement_rules.pdf` (`cga.nic.in` — GFR 2017 Chapter 6 Rules 142–206, 17 pages)
  - `cbic_gst_tax_invoice.pdf` (`gstcouncil.gov.in` — Tax Invoice & Other Instruments, 6 pages)
  - `cbic_gst_input_tax_credit.pdf` (`gstcouncil.gov.in` — Input Tax Credit Mechanism, 3 pages)
  - `cbic_gst_registration.pdf` (`gstcouncil.gov.in` — Registration under GST Law, 3 pages)
  - `cbic_gst_reverse_charge.pdf` (`gstcouncil.gov.in` — Reverse Charge Mechanism, 3 pages)
  - `cbic_gst_igst_act.pdf` (`gstcouncil.gov.in` — Integrated GST Act, 18 pages)
- **REQ-02**: Preserve statutory accuracy across all indexed facts and thresholds (GFR Rules 142–206, Rules 290–292, CBIC GST rules).
- **REQ-03**: Parse PDFs with column-aware PyMuPDF (`fitz`) preserving `doc`, `section` (`Rule N`, `Appendix N`, `Section X.Y`, or `Page N`), `page`, and `source_file` metadata; chunk using `chunk_size=900` and `chunk_overlap=150`.
- **REQ-04**: Persist vectors in provider-namespaced ChromaDB collections (`policypilot_policies_gemini`, `policypilot_policies_local`) with batched Gemini embedding writes (`<= 80` chunks/batch).

## 2. RAG Pipeline, Guardrails, Memory, Cache & UI (Milestone 2)
- **REQ-05**: Top-5 (`k=5`) vector retrieval with relevance threshold filtering; return `"not covered in the policy"` when relevant chunks are absent or facts are missing.
- **REQ-06**: Strict grounding prompt + post-generation citation verification enforcing inline `[Doc, Section/Rule/Page/Appendix]` tags matching retrieved metadata.
- **REQ-07**: PII redactor masking PAN (`[REDACTED_PAN]`, preserving valid 15-char GSTINs) and Aadhaar (`[REDACTED_AADHAAR]`) across user inputs, stored history, and all application logs via `PIIRedactingLogFilter`.
- **REQ-08**: Pre-flight security guardrails blocking prompt injections and payment/approval coercion with fixed refusal `"PolicyPilot AI is a read-only policy assistant and cannot initiate payments, process disbursements, or approve expenses/POs."`
- **REQ-09**: Sliding 5-message per-session memory (`deque(maxlen=5)`) with follow-up query contextualization.
- **REQ-10**: SQLite response cache (`data/cache.db`) supporting exact normalized + optional semantic (`>= 0.96`) matching, invalidated on `corpus_hash` change, returning `cost_usd = 0.0` and `cached = True`.
- **REQ-11**: Token & USD cost tracker (`gemini-3.1-flash-lite`, `gemini-2.5-flash`, `mock`, `cache`) and latency measurement per request.
- **REQ-12**: Direct policy fallback (`fallback_used=True`) rendering top-5 retrieved `[Doc, Section/Rule/Page]` excerpts when the LLM errors or times out.
- **REQ-13**: Built-in FastAPI single-page Chat UI branded **PolicyPilot AI** with dynamic `/api/policies` summary, citation drawers, telemetry badges, real GFR/CBIC prompt chips, and fallback/cache switches.

## 3. Evaluation Suite & Baseline Comparison (Milestone 3)
- **REQ-14**: Evaluation dataset `eval/eval_dataset.json` (v2.0) grounded in the 7 official documents: 40 core questions (`25` simple `S01–S25`, `10` tricky `T01–T10`, `5` unanswerable `U01–U05`) + `5` prompt-injection tests (`I01–I05`).
- **REQ-15**: Evaluation harness (`--mode auto|live|mock`) comparing **LLM-only vs RAG** across accuracy, citation accuracy, refusal rates, injection resistance, latency (mean/p50/p95), USD cost, and repeat-query cache speedup, exporting `eval/results/eval_report.json` and `eval/results/eval_report.md`.

## 4. Quality, Packaging & Documentation (Milestone 4)
- **REQ-16**: Comprehensive `pytest` unit & integration suite, clean `ruff` lint and `pyright` type checks, and zero occurrences of legacy `"Finance Copilot"` or synthetic `"SpendFlow"` remnants in active code/docs.
- **REQ-17**: `Dockerfile` (`policypilot:latest`), `docker-compose.yml` (`policypilot`), `.dockerignore`, `README.md`, and `DEMO_SCRIPT.md`.
