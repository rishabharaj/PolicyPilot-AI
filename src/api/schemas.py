"""Pydantic request and response schemas for PolicyPilot AI HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    force_fallback: bool = False
    use_cache: bool = True


class CitationItem(BaseModel):
    doc: str
    section: str
    section_title: str
    page: int
    source_file: str
    distance: float
    content: str
    citation_tag: str


class TelemetryResponse(BaseModel):
    latency_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    provider: str
    model: str
    cached: bool = False
    cache_match_type: str = "miss"
    fallback_used: bool = False


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    citation_tags: list[str] = Field(default_factory=list)
    telemetry: TelemetryResponse
    session_id: str
    redacted_query: str
    contextualized_query: str
    was_contextualized: bool = False
    pii_redacted_count: int = 0
    gstin_preserved_count: int = 0
    guardrail_blocked: bool = False
    guardrail_type: str = "none"
    fallback_used: bool = False
    corpus_hash: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    llm_provider: str
    embedding_provider: str
    llm_model: str
    embedding_model: str
    collection_name: str
    indexed_chunks: int
    corpus_hash: str
    cache_entries: int


class IngestResponse(BaseModel):
    collection_name: str
    embedding_provider: str
    embedding_model: str
    chunk_count: int
    source_files: list[str]
    corpus_hash: str


class SessionClearResponse(BaseModel):
    session_id: str
    cleared: bool


class CacheClearResponse(BaseModel):
    cleared_entries: int


class PolicyDocumentInfo(BaseModel):
    doc: str
    source_file: str
    pages: int
    chunks: int
    size_bytes: int


class PoliciesResponse(BaseModel):
    policies: list[PolicyDocumentInfo] = Field(default_factory=list)
    total_documents: int
    total_pages: int
    total_chunks: int
    collection_name: str
    corpus_hash: str
