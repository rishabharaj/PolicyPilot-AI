"""FastAPI application and endpoints for PolicyPilot AI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    CacheClearResponse,
    ChatRequest,
    ChatResponse,
    CitationItem,
    HealthResponse,
    IngestResponse,
    PoliciesResponse,
    PolicyDocumentInfo,
    SessionClearResponse,
    TelemetryResponse,
)
from src.config import Settings, get_settings
from src.ingestion.ingest import compute_corpus_hash, ingest_policies, read_ingestion_manifest
from src.ingestion.pdf_loader import get_policy_files_metadata
from src.logging_config import configure_logging
from src.rag.pipeline import PolicyPilotPipeline

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
logger = logging.getLogger("policypilot.api")


def _build_pipeline(settings: Settings) -> PolicyPilotPipeline:
    pipeline = PolicyPilotPipeline(settings=settings)
    pdfs = list(settings.policies_dir.glob("*.pdf")) if settings.policies_dir.exists() else []
    if pdfs:
        manifest = read_ingestion_manifest(settings)
        expected_hash = compute_corpus_hash(settings.policies_dir)
        chunk_count = pipeline.get_indexed_chunk_count()
        stale_manifest = not manifest or manifest.get("corpus_hash") != expected_hash
        missing_local_embedder = (
            settings.effective_embedding_provider == "local"
            and not settings.local_embedder_path.exists()
        )
        if chunk_count == 0 or stale_manifest or missing_local_embedder:
            logger.info("Chroma collection missing or stale at startup; running policy ingestion.")
            ingest_policies(settings=settings, reset_collection=chunk_count > 0)
            pipeline.reload_vector_store()
    return pipeline


def create_app(
    settings: Settings | None = None,
    pipeline: PolicyPilotPipeline | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        configure_logging(resolved_settings.log_level)
        for uvicorn_logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
            uv_logger = logging.getLogger(uvicorn_logger_name)
            for flt in logging.getLogger("policypilot").filters:
                if flt not in uv_logger.filters:
                    uv_logger.addFilter(flt)
                for handler in uv_logger.handlers:
                    if flt not in handler.filters:
                        handler.addFilter(flt)

        if pipeline is not None:
            application.state.pipeline = pipeline
        elif not hasattr(application.state, "pipeline") or application.state.pipeline is None:
            application.state.pipeline = _build_pipeline(resolved_settings)

        application.state.settings = resolved_settings
        yield

    application = FastAPI(
        title="PolicyPilot AI",
        description="Policy-grounded RAG assistant for corporate finance teams",
        version="0.1.0",
        lifespan=lifespan,
    )

    if pipeline is not None:
        application.state.pipeline = pipeline
    application.state.settings = resolved_settings

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _get_pipeline(request: Request) -> PolicyPilotPipeline:
        pl = getattr(request.app.state, "pipeline", None)
        if pl is None:
            pl = _build_pipeline(resolved_settings)
            request.app.state.pipeline = pl
        return pl

    @application.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Chat UI assets not found.")
        return FileResponse(index_file)

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        pl = _get_pipeline(request)
        cfg: Settings = request.app.state.settings
        return HealthResponse(
            status="ok",
            app_name=cfg.app_name,
            llm_provider=cfg.effective_llm_provider,
            embedding_provider=cfg.effective_embedding_provider,
            llm_model=cfg.active_llm_model,
            embedding_model=cfg.active_embedding_model,
            collection_name=cfg.get_chroma_collection_name(),
            indexed_chunks=pl.get_indexed_chunk_count(),
            corpus_hash=compute_corpus_hash(cfg.policies_dir),
            cache_entries=pl.cache.count(),
        )

    @application.get("/api/policies", response_model=PoliciesResponse)
    def list_policies(request: Request) -> PoliciesResponse:
        pl = _get_pipeline(request)
        cfg: Settings = request.app.state.settings
        pdf_records = get_policy_files_metadata(cfg.policies_dir)
        chunk_counts = pl.get_chunk_counts_by_file()
        items = [
            PolicyDocumentInfo(
                doc=rec.doc,
                source_file=rec.source_file,
                pages=rec.pages,
                chunks=chunk_counts.get(rec.source_file, 0),
                size_bytes=rec.size_bytes,
            )
            for rec in pdf_records
        ]
        return PoliciesResponse(
            policies=items,
            total_documents=len(items),
            total_pages=sum(item.pages for item in items),
            total_chunks=sum(item.chunks for item in items),
            collection_name=cfg.get_chroma_collection_name(),
            corpus_hash=compute_corpus_hash(cfg.policies_dir),
        )

    @application.post("/api/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        pl = _get_pipeline(request)
        result = pl.ask(
            query=payload.query,
            session_id=payload.session_id,
            force_fallback=payload.force_fallback,
            use_cache=payload.use_cache,
        )
        if result.telemetry is None:
            raise HTTPException(status_code=500, detail="Pipeline returned empty telemetry.")

        return ChatResponse(
            answer=result.answer,
            citations=[CitationItem(**asdict(c), citation_tag=c.citation_tag) for c in result.citations],
            citation_tags=result.citation_tags,
            telemetry=TelemetryResponse(**asdict(result.telemetry)),
            session_id=result.session_id,
            redacted_query=result.redacted_query,
            contextualized_query=result.contextualized_query,
            was_contextualized=result.was_contextualized,
            pii_redacted_count=result.pii_redacted_count,
            gstin_preserved_count=result.gstin_preserved_count,
            guardrail_blocked=result.guardrail_blocked,
            guardrail_type=result.guardrail_type,
            fallback_used=result.fallback_used,
            corpus_hash=result.corpus_hash,
        )

    @application.post("/api/ingest", response_model=IngestResponse)
    def trigger_ingest(request: Request) -> IngestResponse:
        cfg: Settings = request.app.state.settings
        pl = _get_pipeline(request)
        res = ingest_policies(settings=cfg, reset_collection=True)
        pl.reload_vector_store()
        pl.cache.invalidate_stale(res.corpus_hash)
        return IngestResponse(**asdict(res))

    @application.delete("/api/sessions/{session_id}", response_model=SessionClearResponse)
    def clear_session(session_id: str, request: Request) -> SessionClearResponse:
        pl = _get_pipeline(request)
        cleared = pl.memory.clear_session(session_id)
        return SessionClearResponse(session_id=session_id, cleared=cleared)

    @application.post("/api/cache/clear", response_model=CacheClearResponse)
    def clear_cache(request: Request) -> CacheClearResponse:
        pl = _get_pipeline(request)
        cleared = pl.cache.clear()
        return CacheClearResponse(cleared_entries=cleared)

    return application


app = create_app()
