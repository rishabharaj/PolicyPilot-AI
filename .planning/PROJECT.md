# PolicyPilot AI — Project Overview

## Vision
**PolicyPilot AI** is a policy-grounded Retrieval-Augmented Generation (RAG) assistant for Indian finance, procurement, and GST compliance teams. It answers queries strictly from **7 official Government of India public statutory documents** (**GFR 2017 Expenditure Rules**, **GFR 2017 Procurement Rules**, and **5 CBIC/GST Council Flyers** on Tax Invoice, Input Tax Credit, Registration, Reverse Charge Mechanism, and IGST Act), providing verifiable inline `[Doc, Section/Rule/Page]` citations, deterministic guardrails, PII protection, session memory, cost/latency telemetry, and response caching.

## Technical Stack
- **Runtime**: Python 3.11 (`uv` package manager)
- **Web & UI**: FastAPI + Uvicorn serving a single-page glassmorphic Chat UI (`src/static/`)
- **Orchestration & Chunking**: LangChain (`langchain-core`, `langchain-text-splitters`, `langchain-chroma`, `langchain-google-genai`)
- **Vector Store**: Persistent ChromaDB (`data/chroma_db/`) with provider-isolated collections (`policypilot_policies_gemini`, `policypilot_policies_local`)
- **Official Corpus Ingestion & Parsing**: `scripts/fetch_official_policies.py` (official `cga.nic.in` & `gstcouncil.gov.in` downloads) + column-aware PyMuPDF (`fitz`) parser (`src/ingestion/pdf_loader.py`)
- **Cache & Persistence**: SQLite (`data/cache.db`)
- **Providers**: Primary Gemini (`gemini-3.1-flash-lite` + `gemini-embedding-001`) with offline local/mock fallback (`LLM_PROVIDER=mock`, `EMBEDDING_PROVIDER=local`)
- **Containerization**: Docker (`policypilot:latest`) & Docker Compose (`policypilot`)

## Scope & Boundaries
- Read-only policy advisory assistant; cannot initiate payments, disburse funds, or approve purchases/claims.
- Grounded strictly in official public statutory texts:
  - **GFR 2017 Expenditure & Procurement Rules (`cga.nic.in`)**: General financial principles (`Rule 21`, `Rule 30`, `Rule 35`), Rule 149 GeM slabs (`₹50,000` / `₹30,00,000`), Rule 154 direct purchase (`₹25,000`), Rule 155 LPC (`₹25,000`–`₹2,50,000`), Rule 161 advertised tender (`₹25 Lakhs+`), Rule 170–171 bid/performance security (`2%–5%` / `5%–10%`), and Rule 290 T.A. `60-day` claim limit.
  - **CBIC / GST Council e-Version Flyers (`gstcouncil.gov.in`)**: Tax Invoice particulars & `₹50,000` recipient threshold, Input Tax Credit & `180-day` payment reversal, GST Registration (`₹20 Lakh` / `₹10 Lakh` / Sec 24), Reverse Charge Mechanism (`Sec 9(3)` / `9(4)`), and IGST Act (`inter-State` supply, zero-rated exports).
- Never fabricates answers outside indexed policy chunks; falls back cleanly to top retrieved policy excerpts if the LLM fails.
