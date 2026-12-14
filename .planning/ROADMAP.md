# PolicyPilot AI — Roadmap

| Milestone | Scope | Key Deliverables | Status |
|---|---|---|---|
| **Foundation** | Project scaffolding, Python 3.11 `.venv`, Gemini-only config, PII-safe logging | `pyproject.toml`, `.env.example`, `src/config.py`, `src/logging_config.py`, `.planning/` | Completed |
| **Milestone 1** | Official GFR 2017 & CBIC GST PDFs (`65p`, `7 docs`), column-aware PyMuPDF parsing, chunking (`900/150`), ChromaDB indexing | `scripts/fetch_official_policies.py`, `src/ingestion/pdf_loader.py`, `src/ingestion/embeddings.py`, `src/ingestion/ingest.py` | Completed |
| **Milestone 2** | Guardrails (PII, injection, read-only refusal), 5-msg memory, SQLite cache, Gemini RAG chain + fallback, FastAPI (`/api/policies`, `/api/chat`) + glassmorphic Chat UI | `src/guardrails/`, `src/rag/`, `src/api/`, `src/static/` | Completed |
| **Milestone 3** | Official-data 40+5 evaluation dataset, metrics & live Gemini LLM-only vs RAG comparison harness | `eval/eval_dataset.json`, `src/eval/metrics.py`, `src/eval/run_eval.py`, `eval/results/` | In Verification |
| **Milestone 4** | Unit & integration tests, Docker artifacts, README (real live benchmarks) & 2-min demo script, live browser verification | `tests/`, `Dockerfile`, `docker-compose.yml`, `README.md`, `DEMO_SCRIPT.md` | In Verification |
