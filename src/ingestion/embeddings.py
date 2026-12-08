"""Embedding provider factory and deterministic offline local embedder."""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path
from typing import Any, cast

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import Settings

logger = logging.getLogger("policypilot.ingestion.embeddings")

_LOCAL_FALLBACK_DIM = 1536


_QUERY_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "what",
        "when",
        "where",
        "who",
        "which",
        "why",
        "how",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "the",
        "a",
        "an",
        "can",
        "could",
        "would",
        "will",
        "tell",
        "me",
        "please",
        "many",
        "much",
    }
)

_WORD_CANONICAL_MAP: dict[str, str] = {
    "meals": "meal",
    "slabs": "slab",
    "caps": "cap",
    "capped": "cap",
    "limits": "limit",
    "rules": "rule",
    "bills": "bill",
    "invoices": "invoice",
    "claims": "claim",
    "expenses": "expense",
    "vendors": "vendor",
    "suppliers": "vendor",
    "supplier": "vendor",
    "approvals": "approval",
    "thresholds": "threshold",
    "receipts": "receipt",
    "rates": "rate",
    "years": "year",
    "retained": "retention",
    "retain": "retention",
    "needed": "required",
    "need": "required",
    "requires": "required",
    "require": "required",
    "mandatory": "required",
    "infra": "infrastructure",
    "saas": "software saas",
    "dinner": "meal",
    "lunch": "meal",
}


def _preprocess_policy_text(text: str) -> str:
    """Normalize currency formatting, abbreviations, and common policy stems."""
    normalized = text.lower()
    # Map ₹10,000 / Rs. 10,000 -> unified token inr_10000
    normalized = re.sub(r"₹\s*([\d,]+)", lambda m: f" inr_{m.group(1).replace(',', '')} ", normalized)
    normalized = re.sub(r"\brs\.?\s*([\d,]+)", lambda m: f" inr_{m.group(1).replace(',', '')} ", normalized)
    normalized = re.sub(r"(\d+),(\d+)", r"\1\2", normalized)
    normalized = re.sub(r"\bpurchase\s+orders?\b", " purchase_order po ", normalized)
    normalized = re.sub(r"\bpos?\b", " purchase_order po ", normalized)
    normalized = re.sub(r"\bauto[\s-]+approv(?:e|al|ed)\b", " autoapprove ", normalized)

    tokens: list[str] = []
    for raw_word in re.findall(r"[a-z0-9_%><=]+", normalized):
        word = str(raw_word)
        if word in _QUERY_FILLER_WORDS:
            continue
        mapped = _WORD_CANONICAL_MAP.get(word, word)
        tokens.extend(mapped.split())
    return " ".join(tokens)


class LocalPolicyEmbeddings(Embeddings):
    """Offline deterministic embeddings using dual word + char_wb TF-IDF (L2-normalized).

    Falls back to a fixed-dimension HashingVectorizer if called before fitting.
    """

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path
        self.word_vectorizer: TfidfVectorizer | None = None
        self.char_vectorizer: TfidfVectorizer | None = None
        self._hashing = HashingVectorizer(
            n_features=_LOCAL_FALLBACK_DIM,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
            preprocessor=_preprocess_policy_text,
            token_pattern=r"(?u)\b[\w%><=]+\b",
        )
        if model_path is not None and model_path.exists():
            self.load(model_path)

    @property
    def is_fitted(self) -> bool:
        return self.word_vectorizer is not None and self.char_vectorizer is not None

    def fit(self, texts: list[str]) -> LocalPolicyEmbeddings:
        """Fit TF-IDF word and subword vectorizers over the indexed policy corpus."""
        if not texts:
            raise ValueError("Cannot fit LocalPolicyEmbeddings on empty text list.")

        word_vec = TfidfVectorizer(
            max_features=1200,
            ngram_range=(1, 2),
            sublinear_tf=True,
            preprocessor=_preprocess_policy_text,
            token_pattern=r"(?u)\b[\w%><=]+\b",
            stop_words=None,
        )
        char_vec = TfidfVectorizer(
            max_features=600,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            preprocessor=_preprocess_policy_text,
        )
        word_vec.fit(texts)
        char_vec.fit(texts)
        self.word_vectorizer = word_vec
        self.char_vectorizer = char_vec

        if self.model_path is not None:
            self.save(self.model_path)
        return self

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "word_vectorizer": self.word_vectorizer,
            "char_vectorizer": self.char_vectorizer,
        }
        with path.open("wb") as fh:
            pickle.dump(payload, fh)

    def load(self, path: Path) -> None:
        with path.open("rb") as fh:
            payload: dict[str, Any] = pickle.load(fh)
        self.word_vectorizer = payload["word_vectorizer"]
        self.char_vectorizer = payload["char_vectorizer"]

    def _transform(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.is_fitted:
            if self.model_path is not None and self.model_path.exists():
                self.load(self.model_path)
            if not self.is_fitted:
                mat = cast(Any, self._hashing.transform(texts))
                return mat.toarray().astype(np.float32).tolist()

        assert self.word_vectorizer is not None
        assert self.char_vectorizer is not None
        word_mat = cast(Any, self.word_vectorizer.transform(texts)).toarray().astype(np.float32)
        char_mat = cast(Any, self.char_vectorizer.transform(texts)).toarray().astype(np.float32) * 0.12
        combined = np.hstack([word_mat, char_mat])
        normed = cast(np.ndarray, normalize(combined, norm="l2", axis=1))
        return normed.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._transform(texts)

    def embed_query(self, text: str) -> list[float]:
        vectors = self._transform([text])
        return vectors[0] if vectors else []


def create_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the active Embeddings provider based on settings."""
    provider = settings.effective_embedding_provider
    if provider == "gemini":
        logger.info("Using Gemini embeddings (%s)", settings.gemini_embedding_model)
        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            api_key=SecretStr(settings.gemini_api_key),
        )
    if provider == "openai":
        logger.info("Using OpenAI embeddings (%s)", settings.openai_embedding_model)
        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=SecretStr(settings.openai_api_key),
        )

    logger.info("Using local TF-IDF offline embeddings (%s)", settings.local_embedder_path)
    return LocalPolicyEmbeddings(model_path=settings.local_embedder_path)
