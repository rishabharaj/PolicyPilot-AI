"""Application settings and provider resolution for PolicyPilot AI."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderName = Literal["gemini", "openai", "mock"]
EmbeddingProviderName = Literal["gemini", "openai", "local"]


class Settings(BaseSettings):
    """Configuration loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "PolicyPilot AI"

    # Providers
    llm_provider: LLMProviderName = Field(default="gemini")
    embedding_provider: EmbeddingProviderName = Field(default="gemini")
    allow_mock_fallback: bool = Field(default=True)

    # Gemini
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")
    gemini_embedding_model: str = Field(default="gemini-embedding-001")

    # OpenAI
    openai_api_key: str = Field(default="")
    openai_model: str = Field(default="gpt-4o-mini")
    openai_embedding_model: str = Field(default="text-embedding-3-small")

    # Retrieval & RAG Tuning
    chunk_size: int = Field(default=900, ge=100)
    chunk_overlap: int = Field(default=150, ge=0)
    top_k: int = Field(default=5, ge=1, le=20)
    memory_window_messages: int = Field(default=5, ge=1, le=20)
    retrieval_max_distance: float = Field(default=0.85, ge=0.0, le=2.0)
    cache_semantic_threshold: float = Field(default=0.96, ge=0.0, le=1.0)

    # Storage paths
    policies_dir: Path = Field(default=Path("data/policies"))
    chroma_dir: Path = Field(default=Path("data/chroma_db"))
    cache_db_path: Path = Field(default=Path("data/cache.db"))
    local_embedder_path: Path = Field(default=Path("data/local_embedder.pkl"))

    # Runtime
    log_level: str = Field(default="INFO")
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)

    @property
    def effective_llm_provider(self) -> LLMProviderName:
        """Resolve runtime LLM provider, falling back to mock when key is missing and allowed."""
        if self.llm_provider == "gemini":
            if self.gemini_api_key.strip():
                return "gemini"
            if self.allow_mock_fallback:
                return "mock"
            raise ValueError(
                "LLM_PROVIDER=gemini requires GEMINI_API_KEY when ALLOW_MOCK_FALLBACK=false."
            )
        if self.llm_provider == "openai":
            if self.openai_api_key.strip():
                return "openai"
            if self.allow_mock_fallback:
                return "mock"
            raise ValueError(
                "LLM_PROVIDER=openai requires OPENAI_API_KEY when ALLOW_MOCK_FALLBACK=false."
            )
        return "mock"

    @property
    def effective_embedding_provider(self) -> EmbeddingProviderName:
        """Resolve runtime embedding provider, falling back to local when key is missing and allowed."""
        if self.embedding_provider == "gemini":
            if self.gemini_api_key.strip():
                return "gemini"
            if self.allow_mock_fallback:
                return "local"
            raise ValueError(
                "EMBEDDING_PROVIDER=gemini requires GEMINI_API_KEY when ALLOW_MOCK_FALLBACK=false."
            )
        if self.embedding_provider == "openai":
            if self.openai_api_key.strip():
                return "openai"
            if self.allow_mock_fallback:
                return "local"
            raise ValueError(
                "EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY when ALLOW_MOCK_FALLBACK=false."
            )
        return "local"

    @property
    def active_llm_model(self) -> str:
        provider = self.effective_llm_provider
        if provider == "gemini":
            return self.gemini_model
        if provider == "openai":
            return self.openai_model
        return "mock"

    @property
    def active_embedding_model(self) -> str:
        provider = self.effective_embedding_provider
        if provider == "gemini":
            return self.gemini_embedding_model
        if provider == "openai":
            return self.openai_embedding_model
        return "local-tfidf-svd"

    def get_chroma_collection_name(
        self, provider: EmbeddingProviderName | None = None
    ) -> str:
        """Return provider-isolated Chroma collection name."""
        resolved = provider or self.effective_embedding_provider
        return f"policypilot_policies_{resolved}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
