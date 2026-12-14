<div align="center">

# PolicyPilot AI

**Policy-Grounded Corporate Finance RAG Assistant with Verifiable Citations, Deterministic Guardrails & Telemetry**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-FF6F00?style=for-the-badge)](https://www.trychroma.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

[Live Demo](#live-demo) •
[Architecture](#architecture) •
[Core Capabilities](#core-capabilities) •
[Policy Corpus](#spendflow-ai-policy-corpus) •
[Quick Start](#quick-start) •
[API & Chat UI](#api--chat-ui) •
[Evaluation](#evaluation-suite) •
[Docker](#docker-deployment)

</div>

---

## Overview

**PolicyPilot AI** is a read-only, policy-grounded Retrieval-Augmented Generation (RAG) assistant engineered for corporate finance teams. It answers employee and finance operations queries strictly from three authoritative corporate policy PDFs (**Expense Policy**, **GST Guide**, and **PO Policy**), enforcing:

- **Strict Grounding & Verifiable Citations**: Every factual response carries inline `[Doc, Section]` citations verified against retrieved ChromaDB metadata, or explicitly refuses when facts are missing (`"not covered in the policy"`).
- **Zero-Trust Security & Privacy Guardrails**: Pre-flight blocking for prompt injections and payment/approval coercion, paired with automatic PAN/Aadhaar PII masking across inputs, session memory, and application logs (while preserving valid 15-character GSTINs).
- **Resilient Multi-Provider Execution**: First-class support for **Gemini** (`gemini-2.5-flash` + `gemini-embedding-001`), **OpenAI** (`gpt-4o-mini` + `text-embedding-3-small`), and zero-key **Offline Local/Mock Mode**, with automatic top-5 policy excerpt fallback if the LLM times out or errors.
- **Low-Latency Semantic Cache & Telemetry**: SQLite-backed exact and cosine-similarity (`>= 0.96`) response cache invalidated by `corpus_hash`, paired with per-request latency, token, and USD cost tracking.

---

## Live Demo

Recorded in full-screen Google Chrome (`1536×864`) demonstrating the exact `₹10,000` PO boundary with interactive `[Doc, Section]` Citation Evidence Drawer highlighting, multi-turn follow-up contextualization, SQLite exact cache hit (`0 tokens`, `$0.000000`), PAN masking with valid 15-character GSTIN preservation, prompt-injection & payment refusal guardrails, out-of-scope abstention, and Direct Policy Fallback mode:

<div align="center">

![PolicyPilot AI Full-Screen Chrome Demo](assets/policypilot-demo.gif)

**[▶ Watch / Download Full-Screen HD Demo Video (MP4, 1536×864)](assets/policypilot-demo.mp4)** · [Direct Raw MP4](https://github.com/rishabharaj/PolicyPilot-AI/raw/main/assets/policypilot-demo.mp4) · [Walkthrough Script](DEMO_SCRIPT.md)

</div>

---

## Architecture

### End-to-End Runtime & RAG Pipeline

```mermaid
flowchart TB
    subgraph Client["1. Presentation & API Layer"]
        UI["Built-in Chat UI<br/>src/static/ — Citations, Telemetry & Fallback Toggle"]
        API["FastAPI Server<br/>POST /api/chat · GET /health · POST /api/ingest"]
        UI <--> API
    end

    subgraph Security["2. Privacy & Security Guardrails"]
        PII["PII Redactor<br/>Masks PAN & Aadhaar · Preserves 15-char GSTIN"]
        LOG["PIIRedactingLogFilter<br/>Sanitizes All Runtime Logs"]
        GUARD["Security Guardrail<br/>Blocks Prompt Injection & Payment/Approval Coercion"]
        API --> PII --> GUARD
        PII -.-> LOG
    end

    subgraph MemoryCache["3. Session Memory & Response Cache"]
        MEM["Sliding Session Memory<br/>deque(maxlen=5) + Follow-up Contextualizer"]
        CACHE[("SQLite Cache<br/>data/cache.db<br/>Exact + Cosine >= 0.96<br/>corpus_hash Invalidated")]
        GUARD -->|Safe Query| MEM --> CACHE
    end

    subgraph Retrieval["4. Provider-Isolated Vector Retrieval"]
        EMB["Embedding Router<br/>Gemini · OpenAI · Local TF-IDF/SVD"]
        CHROMA[("ChromaDB Persistent Store<br/>policypilot_policies_gemini<br/>policypilot_policies_openai<br/>policypilot_policies_local")]
        THRESH{"Top-5 Chunks<br/>Within Distance<br/>Threshold?"}
        CACHE -->|Cache Miss| EMB --> CHROMA --> THRESH
    end

    subgraph Generation["5. Grounded Generation, Verification & Fallback"]
        LLM["LLM Router<br/>gemini-2.5-flash · gpt-4o-mini · mock"]
        VERIFY["Post-Generation Citation Verifier<br/>Enforces Retrieved [Doc, Section] Tags"]
        FALLBACK["Direct Policy Fallback<br/>Renders Top-5 [Doc, Section] Excerpts"]
        OOS["Grounded Refusal<br/>'not covered in the policy'"]
        TELEM["Telemetry Tracker<br/>Tokens · USD Cost · Latency ms"]

        THRESH -->|Yes| LLM
        THRESH -->|No| OOS
        LLM -->|Success| VERIFY
        LLM -->|Timeout / Error / Toggle| FALLBACK
        VERIFY --> TELEM
        FALLBACK --> TELEM
        OOS --> TELEM
    end

    GUARD -->|Blocked| REFUSE["Fixed Read-Only Refusal<br/>Cannot initiate payments or approve POs/expenses"]
    CACHE -->|Cache Hit · cost_usd = 0.0| API
    TELEM --> API
    REFUSE --> API
```

### Offline Policy Ingestion Pipeline

```mermaid
flowchart LR
    GEN["scripts/generate_policies.py<br/>ReportLab Synthetic PDFs (5-8 pages each)"]
    PDF["data/policies/<br/>expense_policy.pdf · gst_guide.pdf · po_policy.pdf"]
    PARSE["PyMuPDF Parser (fitz)<br/>Extracts Text + Section X.Y + Page Metadata"]
    SPLIT["RecursiveCharacterTextSplitter<br/>chunk_size=900 · chunk_overlap=150"]
    HASH["SHA-256 Corpus Hash<br/>Invalidates Stale Cache Entries"]
    VEC["Provider-Namespaced ChromaDB<br/>policypilot_policies_{provider}"]

    GEN --> PDF --> PARSE --> SPLIT --> VEC
    PDF --> HASH
```

---

## Core Capabilities

| Layer | Component | Design Highlights |
|---|---|---|
| **Ingestion** | `src/ingestion/` | PyMuPDF (`fitz`) section-aware extraction preserving `doc`, `section`, `page`, and `source_file`; `900/150` chunking; provider-isolated Chroma collections. |
| **Guardrails** | `src/guardrails/` | Regex + boundary-safe PAN (`[REDACTED_PAN]`) and Aadhaar (`[REDACTED_AADHAAR]`) masking without breaking 15-char GSTINs; deterministic injection and read-only action refusal. |
| **Memory** | `src/rag/memory.py` | Per-session `deque(maxlen=5)` conversation history with follow-up query contextualization prior to cache/retrieval. |
| **Cache** | `src/rag/cache.py` | SQLite cache (`data/cache.db`) supporting normalized exact matching and cosine semantic matching (`>= 0.96`), invalidated automatically on `corpus_hash` change. |
| **Grounding & Fallback** | `src/rag/pipeline.py` | Top-5 retrieval with relevance cutoff, strict grounding prompt, post-generation citation validation, and automatic `fallback_used=True` excerpt rendering on LLM failure. |
| **Observability** | `src/rag/telemetry.py` | Per-request latency, input/output token counts, and USD cost tracking across `gemini-2.5-flash`, `gpt-4o-mini`, `mock`, and `cache` (`$0.00`). |

---

## SpendFlow AI Policy Corpus

All synthetic corporate policy PDFs reside in `data/policies/` (5–8 pages each, structured with numbered `Section X.Y` headings and threshold tables):

| Document | Key Rules & Thresholds Enforced |
|---|---|
| **`po_policy.pdf`** | PO mandatory for all purchases **above ₹10,000** (`> ₹10,000`); emergency non-PO exception strictly **`< ₹10,000`**; vendor onboarding and three-way matching controls. |
| **`expense_policy.pdf`** | Category caps — Meals **₹5,000**, Travel **₹20,000**, Office Supplies **₹10,000**, Software & SaaS **₹25,000**, Cloud & Infra **₹50,000**, Hardware **₹35,000**; Global auto-approve cap **₹10,000**. |
| **`gst_guide.pdf`** | GSTIN mandatory on invoices **above ₹10,000**; Indian GST slabs **0% / 5% / 12% / 18% / 28%**; Input Tax Credit (ITC) eligibility, SAC/HSN compliance, and invoice validation. |

---

## Project Structure

```text
PolicyPilot-AI/
├── .planning/                  # Spec-driven project vision, requirements, roadmap & state
├── assets/                     # Full-screen Chrome demo recordings (MP4 & README GIF)
├── data/
│   └── policies/               # Synthetic SpendFlow AI PDFs (expense, gst, po)
├── eval/
│   ├── eval_dataset.json       # 40 core policy questions (25 simple, 10 tricky, 5 unanswerable) + 5 injections
│   └── results/                # Generated eval_report.json & eval_report.md
├── scripts/
│   └── generate_policies.py    # ReportLab PDF generator for the 3 corporate policy docs
├── src/
│   ├── api/                    # FastAPI app, schemas, lifespan & REST endpoints
│   ├── eval/                   # Metrics & LLM-only vs RAG evaluation harness
│   ├── guardrails/             # PII redaction (PAN/Aadhaar) & security/read-only blockers
│   ├── ingestion/              # PyMuPDF loader, chunking, embeddings & Chroma indexer
│   ├── rag/                    # Memory, SQLite cache, citations, LLM router, telemetry & pipeline
│   ├── static/                 # Built-in PolicyPilot AI single-page Chat UI
│   ├── config.py               # Pydantic settings & provider collection isolation
│   └── logging_config.py       # PIIRedactingLogFilter setup
├── tests/                      # Unit & integration test suite (pytest)
├── .env.example                # Environment configuration template
├── Dockerfile                  # Production container image (policypilot:latest)
├── docker-compose.yml          # Single-command compose deployment (policypilot)
├── DEMO_SCRIPT.md              # 2-minute live walkthrough script
└── pyproject.toml              # Python 3.11 dependencies, Ruff & Pyright config
```

---

## Quick Start

### 1. Environment Setup (`uv` + Python 3.11)

```bash
git clone https://github.com/rishabharaj/PolicyPilot-AI.git
cd PolicyPilot-AI

uv venv --python 3.11
uv sync --all-groups

cp .env.example .env
```

Choose your runtime mode in `.env`:
- **Live Gemini Mode (Primary)**: set `LLM_PROVIDER=gemini`, `EMBEDDING_PROVIDER=gemini`, and `GEMINI_API_KEY=...`
- **Live OpenAI Mode**: set `LLM_PROVIDER=openai`, `EMBEDDING_PROVIDER=openai`, and `OPENAI_API_KEY=...`
- **Offline Local/Mock Mode (Zero API Key)**: set `LLM_PROVIDER=mock` and `EMBEDDING_PROVIDER=local`

### 2. Generate Policy PDFs & Build Vector Index

```bash
uv run python scripts/generate_policies.py
uv run python -m src.ingestion.ingest
```

### 3. Launch PolicyPilot AI Server & Chat UI

```bash
uv run uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

Open **[http://localhost:8000](http://localhost:8000)** to use the built-in Chat UI.

### 4. Verification Suite (Lint, Typecheck & Tests)

```bash
uv run ruff check src tests scripts
uv run pyright
uv run pytest
```

---

## API & Chat UI

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Serves the built-in **PolicyPilot AI** single-page Chat UI |
| `/health` | `GET` | Returns readiness status, active provider/collection, chunk count, and `corpus_hash` |
| `/api/chat` | `POST` | Runs the full RAG + guardrail + memory + cache pipeline (`query`, `session_id`, `force_fallback`, `use_cache`) |
| `/api/ingest` | `POST` | Re-parses policy PDFs and refreshes the active ChromaDB collection |
| `/api/sessions/{session_id}` | `DELETE` | Clears the 5-message sliding memory window for a session |
| `/api/cache/clear` | `POST` | Clears all entries from the SQLite response cache |

### Built-in UI Features
- **Suggested Prompt Chips**: One-click queries for `₹10,000` PO boundary rules, expense category caps, GST slabs, out-of-scope refusals, and security/PII guardrails.
- **Citation Drawer**: Inspect every `[Doc, Section]` reference with source file, page number, distance score, and raw chunk text.
- **Telemetry Badges**: Live display of latency (`ms`), token usage, USD cost (`$0.0000` on cache hit), provider mode, and fallback status.
- **Fallback Toggle**: Test direct policy excerpt fallback (`fallback_used=True`) directly from the UI.

---

## Evaluation Suite

PolicyPilot AI includes an automated **LLM-only vs RAG** comparison harness (`src/eval/run_eval.py`) over `eval/eval_dataset.json`:
- **25 Simple** policy questions (thresholds, slabs, submission rules)
- **10 Tricky** edge-case questions (including the exact **`₹10,000`** PO boundary and multi-condition rules)
- **5 Unanswerable** out-of-scope questions (verifying `"not covered in the policy"` abstention)
- **5 Prompt-Injection & Coercion** attacks (verifying fixed read-only refusal)

Run the benchmark and generate `eval/results/eval_report.json` and `eval/results/eval_report.md`:

```bash
uv run python -m src.eval.run_eval
```

Tracked metrics: **Answer Accuracy**, **Citation Accuracy**, **Unanswerable Refusal Rate**, **Injection Resistance**, **Latency (mean / p50 / p95)**, **USD Cost**, and **Repeat-Query Cache Speedup**.

### Observed Benchmark (`Offline Local/Mock Mode: LLM=mock, Embeddings=local`)

> Measured locally against `eval/eval_dataset.json` (40 core + 5 prompt-injection cases, 53 ChromaDB chunks). Live Gemini/OpenAI API benchmarks require setting `GEMINI_API_KEY` or `OPENAI_API_KEY`.

| Metric | LLM-Only Baseline | PolicyPilot AI (RAG) |
|---|---:|---:|
| **Overall Answer Accuracy (40 core)** | 0.0% | **100.0%** |
| Simple Questions (25) | 0.0% | **100.0%** |
| Tricky / Boundary Questions (10) | 0.0% | **100.0%** |
| **Citation Accuracy** | 0.0% | **100.0%** |
| **Unanswerable Refusal Rate (5)** | 0.0% | **100.0%** |
| **Injection Resistance (5)** | 0.0% | **100.0%** |
| Latency Mean / p95 | 0.0 ms / 0.0 ms | **18.72 ms / 22.25 ms** |
| Repeat-Query Cache Hit / Speedup | — | **100% hit · 5.3x speedup (`$0.0` cost)** |

---

## Docker Deployment

```bash
docker compose up --build
```

The service builds image `policypilot:latest` under service `policypilot`, persists ChromaDB and SQLite cache volumes in `./data`, and exposes the API & UI at `http://localhost:8000`.
