"""SQLite response cache with exact + semantic (>= 0.96) matching and corpus_hash invalidation."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

logger = logging.getLogger("policypilot.rag.cache")


@dataclass(frozen=True)
class CacheLookupResult:
    """Outcome of a cache lookup."""

    hit: bool
    match_type: str = "miss"  # "exact" | "semantic" | "miss"
    similarity: float = 0.0
    payload: dict[str, Any] | None = None


def normalize_cache_query(query: str) -> str:
    """Normalize query text for exact cache lookup while preserving amounts/numbers."""
    text = query.strip().lower()
    text = text.replace("₹", " inr ")
    text = re.sub(r"\brs\.?\s*", " inr ", text)
    text = re.sub(r"(\d),(\d)", r"\1\2", text)
    text = re.sub(r"[^\w\s<>%]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_cache_guards(norm_query: str) -> tuple[tuple[str, ...], frozenset[str]]:
    """Extract numeric literals and canonical policy subjects to prevent false semantic cache hits."""
    numbers = tuple(re.findall(r"\b\d+(?:\.\d+)?%?", norm_query))

    canonical_map: tuple[tuple[str, str], ...] = (
        (r"\bpurchase\s+orders?\b|\bpo\b", "po"),
        (r"\bgstin\b", "gstin"),
        (r"\bgst\b|\bgoods\s+and\s+services\s+tax\b", "gst"),
        (r"\bitc\b|\binput\s+tax\s+credit\b", "itc"),
        (r"\brcm\b|\breverse\s+charge\b", "rcm"),
        (r"\bmeals?\b|\bdinner\b|\blunch\b", "meals"),
        (r"\btravel\b|\bflights?\b|\bhotels?\b", "travel"),
        (r"\boffice\s+supplies\b", "office_supplies"),
        (r"\bsoftware\b|\bsaas\b", "saas"),
        (r"\bcloud\b|\binfra(?:structure)?\b", "cloud"),
        (r"\bhardware\b|\bmonitors?\b", "hardware"),
        (r"\bauto[\s-]+approv(?:e|al)\b", "auto_approve"),
        (r"\bemergency\b", "emergency"),
        (r"\bsplit(?:ting)?\b", "split"),
    )
    subjects: set[str] = set()
    for pattern, label in canonical_map:
        if re.search(pattern, norm_query):
            subjects.add(label)
    return numbers, frozenset(subjects)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class SQLiteResponseCache:
    """Persistent SQLite response cache invalidated on corpus_hash changes."""

    def __init__(self, db_path: Path, semantic_threshold: float = 0.96) -> None:
        self.db_path = db_path
        self.semantic_threshold = semantic_threshold
        self._lock = Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS response_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    normalized_query TEXT NOT NULL,
                    corpus_hash TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    embedding_json TEXT,
                    response_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(normalized_query, corpus_hash, provider)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_cache_lookup
                ON response_cache(corpus_hash, provider, normalized_query)
                """
            )
            conn.commit()

    def invalidate_stale(self, active_corpus_hash: str) -> int:
        """Delete any cached rows belonging to outdated corpus hashes."""
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                "DELETE FROM response_cache WHERE corpus_hash != ?",
                (active_corpus_hash,),
            )
            conn.commit()
            return int(cur.rowcount or 0)

    def get(
        self,
        query: str,
        corpus_hash: str,
        provider: str,
        query_embedding: list[float] | None = None,
    ) -> CacheLookupResult:
        """Check exact normalized match first, then cosine semantic match (>= threshold)."""
        norm_q = normalize_cache_query(query)
        if not norm_q:
            return CacheLookupResult(hit=False)

        with self._lock, closing(self._connect()) as conn:
            # Auto-purge entries from stale corpus versions
            conn.execute(
                "DELETE FROM response_cache WHERE corpus_hash != ?",
                (corpus_hash,),
            )
            conn.commit()

            exact_row = conn.execute(
                """
                SELECT response_json
                FROM response_cache
                WHERE normalized_query = ? AND corpus_hash = ? AND provider = ?
                LIMIT 1
                """,
                (norm_q, corpus_hash, provider),
            ).fetchone()

            if exact_row is not None:
                return CacheLookupResult(
                    hit=True,
                    match_type="exact",
                    similarity=1.0,
                    payload=json.loads(exact_row["response_json"]),
                )

            if query_embedding:
                q_nums, q_subjects = _extract_cache_guards(norm_q)
                rows = conn.execute(
                    """
                    SELECT normalized_query, embedding_json, response_json
                    FROM response_cache
                    WHERE corpus_hash = ? AND provider = ? AND embedding_json IS NOT NULL
                    """,
                    (corpus_hash, provider),
                ).fetchall()

                best_sim = -1.0
                best_payload: dict[str, Any] | None = None
                for row in rows:
                    c_nums, c_subjects = _extract_cache_guards(str(row["normalized_query"]))
                    if q_nums != c_nums:
                        continue
                    if (q_subjects or c_subjects) and q_subjects != c_subjects:
                        continue
                    stored_vec = json.loads(row["embedding_json"])
                    sim = _cosine_similarity(query_embedding, stored_vec)
                    if sim > best_sim:
                        best_sim = sim
                        best_payload = json.loads(row["response_json"])

                if best_payload is not None and best_sim >= self.semantic_threshold:
                    return CacheLookupResult(
                        hit=True,
                        match_type="semantic",
                        similarity=round(best_sim, 6),
                        payload=best_payload,
                    )

        return CacheLookupResult(hit=False)

    def set(
        self,
        query: str,
        corpus_hash: str,
        provider: str,
        payload: dict[str, Any],
        query_embedding: list[float] | None = None,
    ) -> None:
        """Store or update a response entry in the SQLite cache."""
        norm_q = normalize_cache_query(query)
        if not norm_q:
            return

        emb_json = json.dumps(query_embedding) if query_embedding else None
        resp_json = json.dumps(payload, ensure_ascii=False)
        now = time.time()

        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO response_cache (
                    normalized_query, corpus_hash, provider, embedding_json, response_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(normalized_query, corpus_hash, provider)
                DO UPDATE SET
                    embedding_json = COALESCE(excluded.embedding_json, response_cache.embedding_json),
                    response_json = excluded.response_json,
                    created_at = excluded.created_at
                """,
                (norm_q, corpus_hash, provider, emb_json, resp_json, now),
            )
            conn.commit()

    def clear(self) -> int:
        """Remove all rows from the cache."""
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM response_cache")
            conn.commit()
            return int(cur.rowcount or 0)

    def count(self) -> int:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM response_cache").fetchone()
            return int(row["cnt"]) if row is not None else 0
