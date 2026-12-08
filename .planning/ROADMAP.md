# PolicyPilot AI — Roadmap

| Milestone | Scope | Key Deliverables | Status |
|---|---|---|---|
| **Foundation** | Project scaffolding, Python 3.11 `.venv`, config, PII-safe logging | `pyproject.toml`, `.env.example`, `src/config.py`, `src/logging_config.py`, `.planning/` | Completed |
| **Milestone 1** | Synthetic policy PDFs (SpendFlow AI thresholds), PyMuPDF section parsing, chunking (`900/150`), ChromaDB indexing | `scripts/generate_policies.py`, `src/ingestion/pdf_loader.py`, `src/ingestion/embeddings.py`, `src/ingestion/ingest.py` | Completed |
| **Milestone 2** | Guardrails (PII, injection, read-only refusal), 5-msg memory, SQLite cache, RAG chain + fallback, FastAPI + Chat UI | `src/guardrails/`, `src/rag/`, `src/api/`, `src/static/` | Completed |
| **Milestone 3** | 40+5 evaluation dataset, metrics & LLM-only vs RAG comparison harness | `eval/eval_dataset.json`, `src/eval/metrics.py`, `src/eval/run_eval.py`, `eval/results/` | Completed |
| **Milestone 4** | Unit & integration tests, Docker artifacts, README & 2-min demo script, full verification | `tests/`, `Dockerfile`, `docker-compose.yml`, `README.md`, `DEMO_SCRIPT.md` | Completed |
