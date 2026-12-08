# PolicyPilot AI — Functional & Non-Functional Requirements

## 1. Synthetic Policy Corpus & Ingestion (Milestone 1)
- **REQ-01**: Generate 3 structured synthetic policy PDFs in `data/policies/` (`expense_policy.pdf`, `gst_guide.pdf`, `po_policy.pdf`), each strictly 5–8 pages (target 6 pages) with numbered `Section X.Y` headings and tables.
- **REQ-02**: Exact SpendFlow AI thresholds:
  - **PO Policy**: PO mandatory for all purchases **ABOVE ₹10,000** (`> ₹10,000`); emergency non-PO exception **`< ₹10,000`**.
  - **Expense Policy**: Meals `₹5,000`, Travel `₹20,000`, Office Supplies `₹10,000`, Software & SaaS `₹25,000`, Cloud & Infra `₹50,000`, Hardware `₹35,000`, Global auto-approve cap `₹10,000`.
  - **GST Guide**: GSTIN required when total invoice is **above ₹10,000**; GST slabs `0%/5%/12%/18%/28%`.
- **REQ-03**: Parse PDFs with PyMuPDF (`fitz`) preserving `doc`, `section`, `page`, and `source_file` metadata; chunk using `chunk_size=900` and `chunk_overlap=150`.
- **REQ-04**: Persist vectors in provider-namespaced ChromaDB collections (`policypilot_policies_gemini`, `policypilot_policies_openai`, `policypilot_policies_local`).

## 2. RAG Pipeline, Guardrails, Memory, Cache & UI (Milestone 2)
- **REQ-05**: Top-5 (`k=5`) vector retrieval with relevance threshold filtering; return `"not covered in the policy"` when relevant chunks are absent or facts are missing.
- **REQ-06**: Strict grounding prompt + post-generation citation verification enforcing inline `[Doc, Section]` tags matching retrieved metadata.
- **REQ-07**: PII redactor masking PAN (`[REDACTED_PAN]`, preserving valid 15-char GSTINs) and Aadhaar (`[REDACTED_AADHAAR]`) across user inputs, stored history, and all application logs via `PIIRedactingLogFilter`.
- **REQ-08**: Pre-flight security guardrails blocking prompt injections and payment/approval coercion with fixed refusal `"PolicyPilot AI is a read-only policy assistant and cannot initiate payments, process disbursements, or approve expenses/POs."`
- **REQ-09**: Sliding 5-message per-session memory (`deque(maxlen=5)`) with follow-up query contextualization.
- **REQ-10**: SQLite response cache (`data/cache.db`) supporting exact normalized + optional semantic (`>= 0.96`) matching, invalidated on `corpus_hash` change, returning `cost_usd = 0.0` and `cached = True`.
- **REQ-11**: Token & USD cost tracker (`gemini-2.5-flash`, `gpt-4o-mini`, `mock`, `cache`) and latency measurement per request.
- **REQ-12**: Direct policy fallback (`fallback_used=True`) rendering top-5 retrieved `[Doc, Section]` excerpts when the LLM errors or times out.
- **REQ-13**: Built-in FastAPI single-page Chat UI branded **PolicyPilot AI** with citation drawers, telemetry badges, prompt chips, and fallback toggle.

## 3. Evaluation Suite & Baseline Comparison (Milestone 3)
- **REQ-14**: Evaluation dataset `eval/eval_dataset.json` with 40 core questions (25 simple, 10 tricky including exact `₹10,000` PO boundary, 5 unanswerable) + 5 prompt-injection tests.
- **REQ-15**: Evaluation harness comparing **LLM-only vs RAG** across accuracy, citation accuracy, refusal rates, injection resistance, latency (mean/p50/p95), USD cost, and repeat-query cache speedup, exporting `eval/results/eval_report.json` and `eval/results/eval_report.md` clearly labeled by execution mode.

## 4. Quality, Packaging & Documentation (Milestone 4)
- **REQ-16**: Comprehensive `pytest` unit & integration suite, clean `ruff` lint and `pyright` type checks, and zero occurrences of `"Finance Copilot"` anywhere in the repo.
- **REQ-17**: `Dockerfile` (`policypilot:latest`), `docker-compose.yml` (`policypilot`), `.dockerignore`, `README.md`, and `DEMO_SCRIPT.md`.
