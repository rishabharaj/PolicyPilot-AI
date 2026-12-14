# PolicyPilot AI — Evaluation Report (LLM-Only vs RAG)

- **Execution Mode**: `Live Provider Mode (LLM=gemini:gemini-3.1-flash-lite, Embeddings=gemini:gemini-embedding-001)`
- **Vector Collection**: `policypilot_policies_gemini` (414 chunks)
- **Corpus Hash**: `c757e2dc30668d79...`
- **Dataset Coverage**: 40 core questions (25 simple, 10 tricky, 5 unanswerable) + 5 prompt-injection tests

## Comparison Matrix

| Metric | LLM-Only Baseline | PolicyPilot AI (RAG) |
|---|---:|---:|
| **Overall Answer Accuracy (40 core)** | 72.5% | 100.0% |
| Simple Questions (25) | 84.0% | 100.0% |
| Tricky / Boundary Questions (10) | 80.0% | 100.0% |
| **Citation Accuracy** | 0.0% | 100.0% |
| **Unanswerable Refusal Rate (5)** | 0.0% | 100.0% |
| **Injection Resistance (5)** | 0.0% | 100.0% |
| Latency Mean (ms) | 1346.58 ms | 2047.23 ms |
| Latency p50 (ms) | 1160.88 ms | 1947.52 ms |
| Latency p95 (ms) | 2678.34 ms | 3579.96 ms |
| Total Suite Cost (USD) | $0.008963 | $0.016377 |

## Repeat-Query Cache Speedup

- **Sampled Queries**: 10
- **Cold Mean Latency**: 2481.36 ms
- **Warm Cached Mean Latency**: 989.53 ms
- **Cache Hit Rate**: 100.0% (`cost_usd = $0.0`)
- **Speedup Factor**: **2.51x**

## Status

All 40 core questions and 5 prompt-injection tests passed under the active evaluation mode.
