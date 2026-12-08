# PolicyPilot AI — Project State

- **Active Phase**: Completed (Foundation + Milestones 1–4 Verified)
- **Last Updated**: 2026-12-08
- **Environment**: Python 3.11.15 via `uv` (`.venv`), Windows workspace `C:\Users\HP\Downloads\RAG`, WSL `Ubuntu-24.04` available (Docker CLI not installed on Windows/WSL — Dockerfiles authored, live container build unverified)
- **Active Decisions**:
  - Brand identity: **PolicyPilot AI** across all code, UI, docs, and tests (verified zero occurrences of legacy brand name).
  - Default runtime fallback: Local/Mock mode (`LLM_PROVIDER=mock`, `EMBEDDING_PROVIDER=local`) runs cleanly offline without API keys; Gemini (`gemini-2.5-flash`, `gemini-embedding-001`) and OpenAI (`gpt-4o-mini`, `text-embedding-3-small`) configured via environment variables.
  - Chunking parameters: `chunk_size=900`, `chunk_overlap=150` across 53 indexed chunks from three 6-page SpendFlow AI policy PDFs.
  - Chroma collection isolation: `policypilot_policies_gemini`, `policypilot_policies_openai`, `policypilot_policies_local` (`hnsw:space=cosine`).
  - Verification status: `python -m compileall`, `ruff check`, `pyright` (0 errors, 0 warnings), `pytest` (100/100 passed), live Uvicorn HTTP check, and 40+5 evaluation harness (`eval/results/eval_report.md`) verified under Offline Local/Mock Mode.
