# PolicyPilot AI — Project State

- **Active Phase**: Official Public Data Cutover & Live Gemini Verification
- **Last Updated**: 2026-12-15
- **Environment**: Python 3.11.15 via `uv` (`.venv`), Windows workspace `C:\Users\HP\Downloads\RAG`, Gemini-only stack (`gemini-3.1-flash-lite` + `gemini-embedding-001`) with offline `mock`/`local` fallback.
- **Active Decisions**:
  - Brand & Provider identity: **PolicyPilot AI**, Gemini-only primary stack (OpenAI code/placeholders completely removed).
  - Official statutory corpus (`65` pages across `7` PDFs in `data/policies/`): fetched via `scripts/fetch_official_policies.py` from official public portals (`cga.nic.in` GFR 2017 Ch. 2, 6, 12 + App. 1; `gstcouncil.gov.in` 5 CBIC GST flyers). All synthetic corporate data removed.
  - Chunking parameters: `chunk_size=900`, `chunk_overlap=150`, yielding `414` chunks across the 7 official PDFs.
  - Chroma collection isolation: `policypilot_policies_gemini` (3072-d `gemini-embedding-001`), `policypilot_policies_local` (`hnsw:space=cosine`).
  - Verification status: `eval/results/eval_report.md` & `.json` verified live under `gemini-3.1-flash-lite` + `gemini-embedding-001` (`100.0%` RAG answer/citation/refusal/injection accuracy vs `72.5%` LLM-only baseline, `2.51x` repeat-query cache speedup); final lint, typecheck, `pytest`, and browser verification running next.
