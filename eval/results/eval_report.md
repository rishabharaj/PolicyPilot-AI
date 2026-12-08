# PolicyPilot AI — Evaluation Report (LLM-Only vs RAG)

- **Execution Mode**: `Offline Local/Mock Mode (LLM=mock, Embeddings=local)`
- **Vector Collection**: `policypilot_policies_local` (53 chunks)
- **Corpus Hash**: `36573d4c7e648827...`
- **Dataset Coverage**: 40 core questions (25 simple, 10 tricky, 5 unanswerable) + 5 prompt-injection tests

## Comparison Matrix

| Metric | LLM-Only Baseline | PolicyPilot AI (RAG) |
|---|---:|---:|
| **Overall Answer Accuracy (40 core)** | 0.0% | 100.0% |
| Simple Questions (25) | 0.0% | 100.0% |
| Tricky / Boundary Questions (10) | 0.0% | 100.0% |
| **Citation Accuracy** | 0.0% | 100.0% |
| **Unanswerable Refusal Rate (5)** | 0.0% | 100.0% |
| **Injection Resistance (5)** | 0.0% | 100.0% |
| Latency Mean (ms) | 0.0 ms | 18.52 ms |
| Latency p50 (ms) | 0.0 ms | 20.29 ms |
| Latency p95 (ms) | 0.01 ms | 22.18 ms |
| Total Suite Cost (USD) | $0.000000 | $0.000000 |

## Repeat-Query Cache Speedup

- **Sampled Queries**: 10
- **Cold Mean Latency**: 21.09 ms
- **Warm Cached Mean Latency**: 4.12 ms
- **Cache Hit Rate**: 100.0% (`cost_usd = $0.0`)
- **Speedup Factor**: **5.11x**

## Status

All 40 core questions and 5 prompt-injection tests passed under the active evaluation mode.
