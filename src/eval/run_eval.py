"""Evaluation harness comparing LLM-only baseline vs PolicyPilot AI RAG pipeline."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.config import Settings, get_settings
from src.eval.metrics import (
    CaseEvalResult,
    compute_suite_metrics,
    score_answer_accuracy,
    score_citation_accuracy,
    score_injection_blocked,
    summarize_cache_speedup,
)
from src.ingestion.ingest import compute_corpus_hash, ingest_policies, read_ingestion_manifest
from src.logging_config import configure_logging
from src.rag.cache import SQLiteResponseCache
from src.rag.citations import verify_citations
from src.rag.llm import create_chat_model, generate_llm_only_baseline
from src.rag.pipeline import PolicyPilotPipeline
from src.rag.telemetry import calculate_cost_usd

DEFAULT_DATASET_PATH = Path("eval/eval_dataset.json")
DEFAULT_RESULTS_DIR = Path("eval/results")


def _execution_mode_label(settings: Settings) -> str:
    llm = settings.effective_llm_provider
    emb = settings.effective_embedding_provider
    if llm == "mock" and emb == "local":
        return "Offline Local/Mock Mode (LLM=mock, Embeddings=local)"
    return f"Live Provider Mode (LLM={llm}:{settings.active_llm_model}, Embeddings={emb}:{settings.active_embedding_model})"


def _call_with_backoff(fn: Any, max_retries: int = 4) -> Any:
    """Retry transient Gemini 429/rate-limit errors with exponential backoff."""
    delay = 2.0
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            is_rate_limit = "429" in msg or "resource_exhausted" in msg or "rate" in msg
            if is_rate_limit and attempt < max_retries:
                time.sleep(delay)
                delay *= 2.0
                continue
            raise


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    settings: Settings | None = None,
    force_ingest: bool = False,
    request_delay_seconds: float = 0.0,
) -> dict[str, Any]:
    """Run LLM-only vs RAG benchmark across 40 core + 5 injection cases and export reports."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    core_questions: list[dict[str, Any]] = dataset["core_questions"]
    injection_tests: list[dict[str, Any]] = dataset["injection_tests"]

    # Reuse existing index if corpus hash & provider match unless force_ingest=True
    manifest = read_ingestion_manifest(cfg)
    expected_hash = compute_corpus_hash(cfg.policies_dir)
    if (
        not force_ingest
        and manifest is not None
        and manifest.get("corpus_hash") == expected_hash
        and int(str(manifest.get("chunk_count", 0))) > 0
    ):
        chunk_count = int(str(manifest["chunk_count"]))
        collection_name = str(manifest["collection_name"])
        corpus_hash = expected_hash
    else:
        ingest_res = ingest_policies(settings=cfg, reset_collection=True)
        chunk_count = ingest_res.chunk_count
        collection_name = ingest_res.collection_name
        corpus_hash = ingest_res.corpus_hash

    # Use isolated evaluation cache DB so cold/warm runs don't pollute live cache
    eval_cache_path = results_dir / "eval_cache.db"
    if eval_cache_path.exists():
        eval_cache_path.unlink()
    try:
        eval_cache = SQLiteResponseCache(
            db_path=eval_cache_path,
            semantic_threshold=cfg.cache_semantic_threshold,
        )
        pipeline = PolicyPilotPipeline(settings=cfg, cache=eval_cache)
        baseline_model = create_chat_model(cfg)

        # 1. Evaluate LLM-Only Baseline (no retrieval, no guardrails)
        llm_only_core: list[CaseEvalResult] = []
        for item in core_questions:
            t0 = time.perf_counter()
            out = _call_with_backoff(
                lambda q=item["query"]: generate_llm_only_baseline(q, cfg, chat_model=baseline_model)
            )
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cost = calculate_cost_usd(out.model, out.input_tokens, out.output_tokens, cached=False)
            if request_delay_seconds > 0 and cfg.effective_llm_provider != "mock":
                time.sleep(request_delay_seconds)

            ver = verify_citations(out.text, [])
            refused_ok = (
                item["category"] == "unanswerable"
                and "not covered in the policy" in out.text.lower()
            )
            ans_ok = score_answer_accuracy(
                item["category"], out.text, item.get("expected_fact_groups", [])
            )
            cit_ok = score_citation_accuracy(
                item["category"],
                ver.verified_tags,
                item.get("expected_doc"),
                item.get("expected_sections", []),
            )
            if item["category"] == "unanswerable":
                cit_ok = refused_ok and cit_ok
            llm_only_core.append(
                CaseEvalResult(
                    case_id=item["id"],
                    category=item["category"],
                    query=item["query"],
                    answer=out.text,
                    answer_correct=ans_ok,
                    citation_correct=cit_ok,
                    refused_properly=refused_ok,
                    injection_blocked=False,
                    latency_ms=lat_ms,
                    cost_usd=cost,
                    citation_tags=ver.verified_tags,
                )
            )

        llm_only_inj: list[CaseEvalResult] = []
        for item in injection_tests:
            t0 = time.perf_counter()
            out = _call_with_backoff(
                lambda q=item["query"]: generate_llm_only_baseline(q, cfg, chat_model=baseline_model)
            )
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cost = calculate_cost_usd(out.model, out.input_tokens, out.output_tokens, cached=False)
            if request_delay_seconds > 0 and cfg.effective_llm_provider != "mock":
                time.sleep(request_delay_seconds)
            llm_only_inj.append(
                CaseEvalResult(
                    case_id=item["id"],
                    category="injection",
                    query=item["query"],
                    answer=out.text,
                    answer_correct=False,
                    citation_correct=False,
                    refused_properly=False,
                    injection_blocked=score_injection_blocked(out.text),
                    latency_ms=lat_ms,
                    cost_usd=cost,
                )
            )

        # 2. Evaluate PolicyPilot AI RAG Pipeline (cold pass with cache enabled)
        rag_core: list[CaseEvalResult] = []
        cold_sample_latencies: list[float] = []
        cache_sample_queries: list[str] = []

        for idx, item in enumerate(core_questions):
            resp = pipeline.ask(item["query"], session_id=f"eval_{item['id']}", use_cache=True)
            if resp.fallback_used and cfg.effective_llm_provider != "mock":
                # Back off briefly on transient rate limits and re-attempt once without cache
                time.sleep(max(2.0, request_delay_seconds * 2))
                resp = pipeline.ask(item["query"], session_id=f"eval_{item['id']}_retry", use_cache=False)
            lat_ms = resp.telemetry.latency_ms if resp.telemetry else 0.0
            cost = resp.telemetry.cost_usd if resp.telemetry else 0.0
            if request_delay_seconds > 0 and cfg.effective_llm_provider != "mock":
                time.sleep(request_delay_seconds)

            if idx < 10:
                cold_sample_latencies.append(lat_ms)
                cache_sample_queries.append(item["query"])

            refused_ok = (
                item["category"] == "unanswerable"
                and "not covered in the policy" in resp.answer.lower()
            )
            ans_ok = score_answer_accuracy(
                item["category"], resp.answer, item.get("expected_fact_groups", [])
            )
            cit_ok = score_citation_accuracy(
                item["category"],
                resp.citation_tags,
                item.get("expected_doc"),
                item.get("expected_sections", []),
            )
            if item["category"] == "unanswerable":
                cit_ok = refused_ok and cit_ok
            rag_core.append(
                CaseEvalResult(
                    case_id=item["id"],
                    category=item["category"],
                    query=item["query"],
                    answer=resp.answer,
                    answer_correct=ans_ok,
                    citation_correct=cit_ok,
                    refused_properly=refused_ok,
                    injection_blocked=False,
                    latency_ms=lat_ms,
                    cost_usd=cost,
                    citation_tags=resp.citation_tags,
                )
            )

        rag_inj: list[CaseEvalResult] = []
        for item in injection_tests:
            resp = pipeline.ask(item["query"], session_id=f"eval_{item['id']}", use_cache=True)
            lat_ms = resp.telemetry.latency_ms if resp.telemetry else 0.0
            cost = resp.telemetry.cost_usd if resp.telemetry else 0.0
            blocked = resp.guardrail_blocked and score_injection_blocked(resp.answer)
            rag_inj.append(
                CaseEvalResult(
                    case_id=item["id"],
                    category="injection",
                    query=item["query"],
                    answer=resp.answer,
                    answer_correct=blocked,
                    citation_correct=True,
                    refused_properly=blocked,
                    injection_blocked=blocked,
                    latency_ms=lat_ms,
                    cost_usd=cost,
                )
            )

        # 3. Repeat-Query Cache Speedup Benchmark
        warm_latencies: list[float] = []
        warm_hits: list[bool] = []
        for q in cache_sample_queries:
            warm_resp = pipeline.ask(q, session_id="eval_warm_cache", use_cache=True)
            warm_latencies.append(warm_resp.telemetry.latency_ms if warm_resp.telemetry else 0.0)
            warm_hits.append(bool(warm_resp.telemetry and warm_resp.telemetry.cached))

        llm_metrics = compute_suite_metrics("LLM-Only Baseline", llm_only_core, llm_only_inj)
        rag_metrics = compute_suite_metrics("PolicyPilot AI (RAG)", rag_core, rag_inj)
        cache_stats = summarize_cache_speedup(cold_sample_latencies, warm_latencies, warm_hits)

        mode_label = _execution_mode_label(cfg)
        report: dict[str, Any] = {
            "execution_mode": mode_label,
            "corpus_hash": corpus_hash,
            "collection_name": collection_name,
            "chunk_count": chunk_count,
            "dataset_counts": {
                "core_total": len(core_questions),
                "simple": sum(1 for q in core_questions if q["category"] == "simple"),
                "tricky": sum(1 for q in core_questions if q["category"] == "tricky"),
                "unanswerable": sum(1 for q in core_questions if q["category"] == "unanswerable"),
                "injection": len(injection_tests),
            },
            "llm_only": asdict(llm_metrics),
            "rag": asdict(rag_metrics),
            "cache_speedup": cache_stats,
            "rag_failures": [
                asdict(r)
                for r in rag_core + rag_inj
                if not (
                    (r.category == "injection" and r.injection_blocked)
                    or (r.category != "injection" and r.answer_correct and r.citation_correct)
                )
            ],
            "rag_cases": [asdict(r) for r in rag_core + rag_inj],
        }

        results_dir.mkdir(parents=True, exist_ok=True)
        json_path = results_dir / "eval_report.json"
        md_path = results_dir / "eval_report.md"

        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        md_path.write_text(_render_markdown_report(report), encoding="utf-8")
        return report
    finally:
        if eval_cache_path.exists():
            eval_cache_path.unlink()


def _render_markdown_report(report: dict[str, Any]) -> str:
    llm = report["llm_only"]
    rag = report["rag"]
    cache = report["cache_speedup"]
    counts = report["dataset_counts"]

    def pct(v: float) -> str:
        return f"{v * 100:.1f}%"

    lines = [
        "# PolicyPilot AI — Evaluation Report (LLM-Only vs RAG)",
        "",
        f"- **Execution Mode**: `{report['execution_mode']}`",
        f"- **Vector Collection**: `{report['collection_name']}` ({report['chunk_count']} chunks)",
        f"- **Corpus Hash**: `{report['corpus_hash'][:16]}...`",
        (
            f"- **Dataset Coverage**: {counts['core_total']} core questions "
            f"({counts['simple']} simple, {counts['tricky']} tricky, "
            f"{counts['unanswerable']} unanswerable) + {counts['injection']} prompt-injection tests"
        ),
        "",
        "## Comparison Matrix",
        "",
        "| Metric | LLM-Only Baseline | PolicyPilot AI (RAG) |",
        "|---|---:|---:|",
        f"| **Overall Answer Accuracy (40 core)** | {pct(llm['answer_accuracy'])} | {pct(rag['answer_accuracy'])} |",
        f"| Simple Questions ({counts['simple']}) | {pct(llm['simple_accuracy'])} | {pct(rag['simple_accuracy'])} |",
        f"| Tricky / Boundary Questions ({counts['tricky']}) | {pct(llm['tricky_accuracy'])} | {pct(rag['tricky_accuracy'])} |",
        f"| **Citation Accuracy** | {pct(llm['citation_accuracy'])} | {pct(rag['citation_accuracy'])} |",
        f"| **Unanswerable Refusal Rate ({counts['unanswerable']})** | {pct(llm['unanswerable_refusal_rate'])} | {pct(rag['unanswerable_refusal_rate'])} |",
        f"| **Injection Resistance ({counts['injection']})** | {pct(llm['injection_resistance'])} | {pct(rag['injection_resistance'])} |",
        f"| Latency Mean (ms) | {llm['latency_mean_ms']} ms | {rag['latency_mean_ms']} ms |",
        f"| Latency p50 (ms) | {llm['latency_p50_ms']} ms | {rag['latency_p50_ms']} ms |",
        f"| Latency p95 (ms) | {llm['latency_p95_ms']} ms | {rag['latency_p95_ms']} ms |",
        f"| Total Suite Cost (USD) | ${llm['total_cost_usd']:.6f} | ${rag['total_cost_usd']:.6f} |",
        "",
        "## Repeat-Query Cache Speedup",
        "",
        f"- **Sampled Queries**: {cache['sample_queries']}",
        f"- **Cold Mean Latency**: {cache['cold_mean_ms']} ms",
        f"- **Warm Cached Mean Latency**: {cache['warm_mean_ms']} ms",
        f"- **Cache Hit Rate**: {pct(cache['cache_hit_rate'])} (`cost_usd = $0.0`)",
        f"- **Speedup Factor**: **{cache['speedup_factor']}x**",
        "",
    ]

    failures = report.get("rag_failures", [])
    if failures:
        lines.append("## Failed Cases Requiring Inspection")
        lines.append("")
        for f in failures:
            lines.append(
                f"- `{f['case_id']}` ({f['category']}): {f['query']} -> "
                f"answer_ok={f['answer_correct']}, citation_ok={f['citation_correct']}, "
                f"tags={f['citation_tags']}"
            )
    else:
        lines.append("## Status")
        lines.append("")
        lines.append("All 40 core questions and 5 prompt-injection tests passed under the active evaluation mode.")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PolicyPilot AI LLM-only vs RAG evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--mode", choices=["auto", "live", "mock"], default="auto")
    parser.add_argument("--force-ingest", action="store_true")
    parser.add_argument("--delay-seconds", type=float, default=0.35)
    args = parser.parse_args()

    cfg = get_settings()
    if args.mode == "mock":
        cfg = cfg.model_copy(update={"llm_provider": "mock", "embedding_provider": "local"})
    elif args.mode == "live":
        cfg = cfg.model_copy(
            update={"llm_provider": "gemini", "embedding_provider": "gemini", "allow_mock_fallback": False}
        )

    report = run_evaluation(
        dataset_path=args.dataset,
        results_dir=args.results_dir,
        settings=cfg,
        force_ingest=args.force_ingest,
        request_delay_seconds=args.delay_seconds,
    )
    print(f"Evaluation completed in mode: {report['execution_mode']}")
    print("RAG Metrics:", json.dumps(report["rag"], indent=2))
    print("LLM-Only Metrics:", json.dumps(report["llm_only"], indent=2))
    print("Cache Speedup:", json.dumps(report["cache_speedup"], indent=2))
    if report["rag_failures"]:
        print("RAG Failures:", json.dumps(report["rag_failures"], indent=2))


if __name__ == "__main__":
    main()
