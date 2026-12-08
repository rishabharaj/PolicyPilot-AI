# PolicyPilot AI — Project Overview

## Vision
**PolicyPilot AI** is a policy-grounded Retrieval-Augmented Generation (RAG) assistant for corporate finance teams. It answers employee and finance team queries strictly from three authoritative corporate policy documents (`Expense Policy`, `GST Guide`, `PO Policy`), providing verifiable inline `[Doc, Section]` citations, deterministic guardrails, PII protection, session memory, cost/latency telemetry, and response caching.

## Technical Stack
- **Runtime**: Python 3.11 (`uv` package manager)
- **Web & UI**: FastAPI + Uvicorn serving a built-in single-page Chat UI (`src/static/`)
- **Orchestration & Chunking**: LangChain (`langchain-core`, `langchain-text-splitters`, `langchain-chroma`, `langchain-google-genai`, `langchain-openai`)
- **Vector Store**: Persistent ChromaDB (`data/chroma_db/`) with provider-isolated collections (`policypilot_policies_gemini`, `policypilot_policies_openai`, `policypilot_policies_local`)
- **PDF Generation & Parsing**: ReportLab (`scripts/generate_policies.py`) and PyMuPDF (`fitz`)
- **Cache & Persistence**: SQLite (`data/cache.db`)
- **Providers**: Primary Gemini (`gemini-2.5-flash` + `gemini-embedding-001`), configurable OpenAI (`gpt-4o-mini` + `text-embedding-3-small`), and offline local/mock mode (`LLM_PROVIDER=mock`, `EMBEDDING_PROVIDER=local`)
- **Containerization**: Docker (`policypilot:latest`) & Docker Compose (`policypilot`)

## Scope & Boundaries
- Read-only policy advisory assistant; cannot initiate payments, disburse funds, or approve expenses/POs.
- Strictly aligned with SpendFlow AI policy thresholds (`₹10,000` PO & GSTIN boundary, `< ₹10,000` emergency non-PO exception, `₹10,000` global auto-approve cap, category caps, and `0%/5%/12%/18%/28%` GST slabs).
- Never fabricates answers outside indexed policy chunks; falls back cleanly to top retrieved policy excerpts if the LLM fails.
