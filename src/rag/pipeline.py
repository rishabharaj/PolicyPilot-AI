"""End-to-end PolicyPilot AI RAG pipeline orchestrator."""

from __future__ import annotations

import concurrent.futures
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from src.config import Settings, get_settings
from src.guardrails.pii import redact_pii_with_stats
from src.guardrails.security import check_query_security
from src.ingestion.embeddings import create_embeddings
from src.ingestion.ingest import compute_corpus_hash
from src.rag.cache import SQLiteResponseCache
from src.rag.citations import RetrievedChunk, verify_citations
from src.rag.llm import (
    NOT_COVERED_RESPONSE,
    create_chat_model,
    generate_grounded_answer,
)
from src.rag.memory import (
    MemoryMessage,
    SessionMemoryStore,
    _deterministic_contextualize,
    contextualize_query,
)
from src.rag.telemetry import TelemetryMetrics, calculate_cost_usd

logger = logging.getLogger("policypilot.rag.pipeline")


@dataclass
class PipelineResponse:
    """Complete structured output from PolicyPilotPipeline.ask()."""

    answer: str
    citations: list[RetrievedChunk] = field(default_factory=list)
    citation_tags: list[str] = field(default_factory=list)
    telemetry: TelemetryMetrics | None = None
    session_id: str = "default"
    redacted_query: str = ""
    contextualized_query: str = ""
    was_contextualized: bool = False
    pii_redacted_count: int = 0
    gstin_preserved_count: int = 0
    guardrail_blocked: bool = False
    guardrail_type: str = "none"
    fallback_used: bool = False
    corpus_hash: str = ""


def render_direct_policy_fallback(chunks: list[RetrievedChunk]) -> str:
    """Render top retrieved [Doc, Section] excerpts when LLM fails or times out (REQ-12)."""
    if not chunks:
        return NOT_COVERED_RESPONSE

    lines = [
        "Direct Policy Excerpts (LLM unavailable — showing top retrieved policy sections):"
    ]
    for idx, chunk in enumerate(chunks[:5], start=1):
        snippet = " ".join(chunk.content.split())
        if len(snippet) > 360:
            snippet = snippet[:357].rstrip() + "..."
        lines.append(f"{idx}. {chunk.citation_tag} (p.{chunk.page}): {snippet}")
    return "\n".join(lines)


class PolicyPilotPipeline:
    """Coordinates guardrails, PII masking, memory, cache, retrieval, LLM & fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        embeddings: Embeddings | None = None,
        chat_model: BaseChatModel | None = None,
        vector_store: Chroma | None = None,
        cache: SQLiteResponseCache | None = None,
        memory: SessionMemoryStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embeddings = embeddings or create_embeddings(self.settings)
        self.chat_model = chat_model if chat_model is not None else create_chat_model(self.settings)
        self.cache = cache or SQLiteResponseCache(
            db_path=self.settings.cache_db_path,
            semantic_threshold=self.settings.cache_semantic_threshold,
        )
        self.memory = memory or SessionMemoryStore(
            max_messages=self.settings.memory_window_messages
        )
        self._vector_store = vector_store

    def _get_vector_store(self) -> Chroma:
        if self._vector_store is not None:
            return self._vector_store
        self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
        collection_name = self.settings.get_chroma_collection_name()
        self._vector_store = Chroma(
            client=client,
            collection_name=collection_name,
            embedding_function=self.embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )
        return self._vector_store

    def reload_vector_store(self) -> None:
        """Reset cached Chroma handle and reload embeddings after re-ingestion."""
        self.embeddings = create_embeddings(self.settings)
        self._vector_store = None

    def get_indexed_chunk_count(self) -> int:
        try:
            vs = self._get_vector_store()
            return int(vs._collection.count())
        except Exception:
            return 0

    def get_chunk_counts_by_file(self) -> dict[str, int]:
        """Return actual indexed chunk counts grouped by source_file from ChromaDB."""
        try:
            vs = self._get_vector_store()
            data = vs._collection.get(include=["metadatas"])
            metadatas = data.get("metadatas") or []
            counts: dict[str, int] = {}
            for meta in metadatas:
                if not isinstance(meta, dict):
                    continue
                src = str(meta.get("source_file", "")).strip()
                if src:
                    counts[src] = counts.get(src, 0) + 1
            return counts
        except Exception:
            return {}

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Retrieve top-k policy chunks within configured distance threshold."""
        vs = self._get_vector_store()
        if int(vs._collection.count()) == 0:
            return []

        raw_results = vs.similarity_search_with_score(query, k=self.settings.top_k)
        filtered: list[RetrievedChunk] = []
        for doc_obj, distance in raw_results:
            dist_val = float(distance)
            if dist_val > self.settings.retrieval_max_distance:
                continue
            meta = doc_obj.metadata or {}
            filtered.append(
                RetrievedChunk(
                    doc=str(meta.get("doc", "Policy")),
                    section=str(meta.get("section", "Section 1.0")),
                    section_title=str(meta.get("section_title", meta.get("section", "Section 1.0"))),
                    page=int(meta.get("page", 1)),
                    source_file=str(meta.get("source_file", "policy.pdf")),
                    distance=round(dist_val, 6),
                    content=doc_obj.page_content,
                )
            )
        return filtered

    def _invoke_with_timeout(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        history_summary: str,
    ):
        timeout = self.settings.llm_timeout_seconds
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(
            generate_grounded_answer,
            query,
            chunks,
            self.settings,
            history_summary,
            self.chat_model,
        )
        try:
            return future.result(timeout=timeout)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _contextualize_with_timeout(
        self,
        query: str,
        history: list[MemoryMessage],
        ctx_llm: BaseChatModel | None,
    ) -> tuple[str, bool]:
        if ctx_llm is None:
            return contextualize_query(query, history, llm=None)
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(contextualize_query, query, history, ctx_llm)
        try:
            return future.result(timeout=self.settings.llm_timeout_seconds)
        except Exception as exc:
            logger.warning(
                "Contextualization timed out or failed (%s); falling back to deterministic rewrite.",
                type(exc).__name__,
            )
            return contextualize_query(query, history, llm=None)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def ask(
        self,
        query: str,
        session_id: str = "default",
        force_fallback: bool = False,
        use_cache: bool = True,
    ) -> PipelineResponse:
        """Process a user policy query through the complete PolicyPilot AI pipeline."""
        start_time = time.perf_counter()
        corpus_hash = compute_corpus_hash(self.settings.policies_dir)

        # 1. PII Redaction on input (mask PAN & Aadhaar, preserve 15-char GSTIN)
        pii_result = redact_pii_with_stats(query)
        safe_query = pii_result.text.strip()
        logger.info("Processing query for session=%s: %s", session_id, safe_query)

        if not safe_query:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            return PipelineResponse(
                answer="Please enter a corporate expense, GST, or purchase order policy question.",
                session_id=session_id,
                redacted_query=safe_query,
                contextualized_query=safe_query,
                pii_redacted_count=pii_result.total_redacted,
                gstin_preserved_count=pii_result.gstin_preserved_count,
                corpus_hash=corpus_hash,
                telemetry=TelemetryMetrics(
                    latency_ms=elapsed_ms,
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    cost_usd=0.0,
                    provider="guardrail",
                    model="guardrail",
                ),
            )

        # 2. Pre-flight security guardrails (prompt injection + read-only payment/approval coercion)
        sec_check = check_query_security(safe_query)
        if not sec_check.allowed:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            return PipelineResponse(
                answer=sec_check.refusal_message,
                session_id=session_id,
                redacted_query=safe_query,
                contextualized_query=safe_query,
                pii_redacted_count=pii_result.total_redacted,
                gstin_preserved_count=pii_result.gstin_preserved_count,
                guardrail_blocked=True,
                guardrail_type=sec_check.violation_type,
                corpus_hash=corpus_hash,
                telemetry=TelemetryMetrics(
                    latency_ms=elapsed_ms,
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    cost_usd=0.0,
                    provider="guardrail",
                    model="guardrail",
                ),
            )

        # 3. Sliding 5-message memory & follow-up contextualization
        history = self.memory.get_history(session_id)
        ctx_llm = (
            None
            if (force_fallback or self.settings.effective_llm_provider == "mock")
            else self.chat_model
        )
        effective_query, was_ctx = self._contextualize_with_timeout(
            safe_query, history, ctx_llm
        )
        history_summary = "\n".join(f"{m.role.capitalize()}: {m.content}" for m in history)
        memory_query = effective_query if was_ctx else safe_query

        if was_ctx:
            ctx_sec = check_query_security(effective_query)
            if ctx_sec.allowed and ctx_llm is not None:
                det_query = _deterministic_contextualize(safe_query, history)
                if det_query != safe_query:
                    ctx_sec = check_query_security(det_query)
            if not ctx_sec.allowed:
                elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                return PipelineResponse(
                    answer=ctx_sec.refusal_message,
                    session_id=session_id,
                    redacted_query=safe_query,
                    contextualized_query=effective_query,
                    was_contextualized=True,
                    pii_redacted_count=pii_result.total_redacted,
                    gstin_preserved_count=pii_result.gstin_preserved_count,
                    guardrail_blocked=True,
                    guardrail_type=ctx_sec.violation_type,
                    corpus_hash=corpus_hash,
                    telemetry=TelemetryMetrics(
                        latency_ms=elapsed_ms,
                        input_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        cost_usd=0.0,
                        provider="guardrail",
                        model="guardrail",
                    ),
                )

        # Compute query embedding once (used for semantic cache check & storage)
        query_embedding: list[float] | None = None
        if use_cache and not force_fallback:
            try:
                query_embedding = self.embeddings.embed_query(effective_query)
            except Exception as exc:
                logger.warning("Embedding computation for cache lookup failed: %s", exc)
                query_embedding = None

        provider_key = f"{self.settings.effective_llm_provider}:{self.settings.effective_embedding_provider}"

        # 4. SQLite cache lookup (exact + semantic >= 0.96, invalidated by corpus_hash)
        if use_cache and not force_fallback:
            cache_hit = self.cache.get(
                query=effective_query,
                corpus_hash=corpus_hash,
                provider=provider_key,
                query_embedding=query_embedding,
            )
            if cache_hit.hit and cache_hit.payload is not None:
                payload = cache_hit.payload
                cached_chunks = [RetrievedChunk(**c) for c in payload.get("citations", [])]
                cached_answer = redact_pii_with_stats(str(payload.get("answer", ""))).text
                self.memory.add_turn(session_id, memory_query, cached_answer)
                elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                return PipelineResponse(
                    answer=cached_answer,
                    citations=cached_chunks,
                    citation_tags=list(payload.get("citation_tags", [])),
                    session_id=session_id,
                    redacted_query=safe_query,
                    contextualized_query=effective_query,
                    was_contextualized=was_ctx,
                    pii_redacted_count=pii_result.total_redacted,
                    gstin_preserved_count=pii_result.gstin_preserved_count,
                    corpus_hash=corpus_hash,
                    telemetry=TelemetryMetrics(
                        latency_ms=elapsed_ms,
                        input_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        cost_usd=0.0,
                        provider="cache",
                        model="cache",
                        cached=True,
                        cache_match_type=cache_hit.match_type,
                        fallback_used=False,
                    ),
                )

        # 5. Top-5 retrieval with distance threshold filtering
        retrieved_chunks = self.retrieve(effective_query)
        if not retrieved_chunks:
            self.memory.add_turn(session_id, memory_query, NOT_COVERED_RESPONSE)
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            return PipelineResponse(
                answer=NOT_COVERED_RESPONSE,
                citations=[],
                citation_tags=[],
                session_id=session_id,
                redacted_query=safe_query,
                contextualized_query=effective_query,
                was_contextualized=was_ctx,
                pii_redacted_count=pii_result.total_redacted,
                gstin_preserved_count=pii_result.gstin_preserved_count,
                corpus_hash=corpus_hash,
                telemetry=TelemetryMetrics(
                    latency_ms=elapsed_ms,
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    cost_usd=0.0,
                    provider=self.settings.effective_llm_provider,
                    model=self.settings.active_llm_model,
                ),
            )

        # 6. Grounded generation or fallback to direct top-5 excerpts
        fallback_used = False
        if force_fallback:
            fallback_used = True
            final_answer = render_direct_policy_fallback(retrieved_chunks)
            verified_chunks = retrieved_chunks[:5]
            verified_tags = [c.citation_tag for c in verified_chunks]
            in_tok, out_tok = 0, 0
            used_provider = "fallback"
            used_model = "fallback"
        else:
            try:
                gen_out = self._invoke_with_timeout(
                    effective_query, retrieved_chunks, history_summary
                )
                ver_res = verify_citations(gen_out.text, retrieved_chunks)
                final_answer = redact_pii_with_stats(ver_res.answer).text
                verified_chunks = ver_res.verified_chunks
                verified_tags = ver_res.verified_tags
                in_tok = gen_out.input_tokens
                out_tok = gen_out.output_tokens
                used_provider = gen_out.provider
                used_model = gen_out.model
            except Exception as exc:
                logger.warning(
                    "LLM invocation failed (%s: %s); activating direct policy fallback.",
                    type(exc).__name__,
                    exc,
                )
                fallback_used = True
                final_answer = render_direct_policy_fallback(retrieved_chunks)
                verified_chunks = retrieved_chunks[:5]
                verified_tags = [c.citation_tag for c in verified_chunks]
                in_tok, out_tok = 0, 0
                used_provider = "fallback"
                used_model = "fallback"

        # 7. Store PII-safe turn in sliding session memory & SQLite cache
        self.memory.add_turn(session_id, memory_query, final_answer)

        if use_cache and not fallback_used:
            cache_payload: dict[str, Any] = {
                "answer": final_answer,
                "citations": [asdict(c) for c in verified_chunks],
                "citation_tags": verified_tags,
            }
            self.cache.set(
                query=effective_query,
                corpus_hash=corpus_hash,
                provider=provider_key,
                payload=cache_payload,
                query_embedding=query_embedding,
            )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        cost_usd = calculate_cost_usd(
            model=used_model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached=False,
        )

        return PipelineResponse(
            answer=final_answer,
            citations=verified_chunks,
            citation_tags=verified_tags,
            session_id=session_id,
            redacted_query=safe_query,
            contextualized_query=effective_query,
            was_contextualized=was_ctx,
            pii_redacted_count=pii_result.total_redacted,
            gstin_preserved_count=pii_result.gstin_preserved_count,
            fallback_used=fallback_used,
            corpus_hash=corpus_hash,
            telemetry=TelemetryMetrics(
                latency_ms=elapsed_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
                cost_usd=cost_usd,
                provider=used_provider,
                model=used_model,
                cached=False,
                cache_match_type="miss",
                fallback_used=fallback_used,
            ),
        )
