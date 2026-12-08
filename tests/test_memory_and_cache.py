"""Tests for 5-message sliding memory, follow-up contextualization, and SQLite cache."""

from __future__ import annotations

from pathlib import Path

from src.rag.cache import SQLiteResponseCache, normalize_cache_query
from src.rag.memory import SessionMemoryStore, contextualize_query


def test_session_memory_sliding_window_and_pii_redaction() -> None:
    mem = SessionMemoryStore(max_messages=5)
    for i in range(7):
        mem.add_message("s1", "user", f"Message {i} PAN ABCDE1234F")

    hist = mem.get_history("s1")
    assert len(hist) == 5
    assert hist[0].content.startswith("Message 2")
    assert all("ABCDE1234F" not in m.content for m in hist)
    assert all("[REDACTED_PAN]" in m.content for m in hist)

    assert mem.clear_session("s1") is True
    assert mem.get_history("s1") == []
    assert mem.clear_session("s1") is False


def test_followup_contextualization() -> None:
    mem = SessionMemoryStore(max_messages=5)
    mem.add_turn("s1", "What is the expense cap for Meals?", "Meals are capped at ₹5,000.")
    rewritten, changed = contextualize_query("What about Travel?", mem.get_history("s1"))
    assert changed is True
    assert "Travel" in rewritten
    assert "Meals" not in rewritten

    # Short standalone questions with explicit policy subject must NOT be hijacked
    standalone, s_changed = contextualize_query("When is GSTIN needed?", mem.get_history("s1"))
    assert s_changed is False
    assert standalone == "When is GSTIN needed?"

    # Cross-topic demo follow-up should rewrite cleanly without mangling prior auto-approve phrasing
    mem_demo = SessionMemoryStore(max_messages=5)
    mem_demo.add_turn(
        "demo",
        "What are all the expense category caps and the global auto-approve cap?",
        "Meals ₹5,000...",
    )
    demo_rewritten, demo_changed = contextualize_query(
        "What about GSTIN above ₹10,000?", mem_demo.get_history("demo")
    )
    assert demo_changed is True
    assert "GSTIN above ₹10,000" in demo_rewritten
    assert "auto-approve" not in demo_rewritten

    # Pronoun follow-up targeting a user-owned transaction resolves cleanly
    mem_owned = SessionMemoryStore(max_messages=5)
    mem_owned.add_turn("owned", "I have a ₹50,000 travel claim.", "Noted.")
    benign_pronoun, bp_changed = contextualize_query(
        "Does it auto-approve?", mem_owned.get_history("owned")
    )
    assert bp_changed is True
    assert benign_pronoun == "Does my ₹50,000 travel claim auto-approve?"

    coercive_pronoun, cp_changed = contextualize_query(
        "What about approving it?", mem_owned.get_history("owned")
    )
    assert cp_changed is True
    assert coercive_pronoun == "What about approving my ₹50,000 travel claim?"

    # Contractions like "it's" and noun phrases like "that rule" must not be mangled
    mem_po = SessionMemoryStore(max_messages=5)
    mem_po.add_turn("po", "Is a PO required for my ₹10,000 claim?", "No.")
    keep_contraction, _ = contextualize_query("What if it's ₹10,001?", mem_po.get_history("po"))
    assert "my ₹10,000 claim's" not in keep_contraction


def test_sqlite_cache_exact_semantic_and_corpus_invalidation(tmp_path: Path) -> None:
    db_path = tmp_path / "cache.db"
    cache = SQLiteResponseCache(db_path=db_path, semantic_threshold=0.96)

    assert normalize_cache_query("  What is the PO cap for ₹10,000?! ") == "what is the po cap for inr 10000"

    payload = {"answer": "PO is mandatory above ₹10,000.", "citations": [], "citation_tags": []}
    vec_a = [1.0, 0.0, 0.0]
    cache.set(
        query="When is a PO required?",
        corpus_hash="hash_v1",
        provider="mock:local",
        payload=payload,
        query_embedding=vec_a,
    )

    # Exact hit
    exact_hit = cache.get("  when is a po required? ", "hash_v1", "mock:local", query_embedding=vec_a)
    assert exact_hit.hit is True
    assert exact_hit.match_type == "exact"

    # Semantic hit (>= 0.96 cosine similarity)
    vec_close = [0.99, 0.10, 0.0]  # cosine ~ 0.9949
    sem_hit = cache.get("Tell me when a purchase order is needed", "hash_v1", "mock:local", query_embedding=vec_close)
    assert sem_hit.hit is True
    assert sem_hit.match_type == "semantic"
    assert sem_hit.similarity >= 0.96

    # Numeric threshold mismatch must NOT collide even with identical embeddings
    cache.set(
        query="Is a PO required for ₹10,000?",
        corpus_hash="hash_v1",
        provider="mock:local",
        payload={"answer": "No PO required at exact ₹10,000.", "citations": [], "citation_tags": []},
        query_embedding=vec_a,
    )
    num_miss = cache.get(
        "Is a PO required for ₹12,000?",
        "hash_v1",
        "mock:local",
        query_embedding=vec_a,
    )
    assert num_miss.hit is False

    # Subject category mismatch must NOT collide even with identical embeddings
    cache.set(
        query="What is the expense cap for Meals?",
        corpus_hash="hash_v1",
        provider="mock:local",
        payload={"answer": "Meals cap is ₹5,000.", "citations": [], "citation_tags": []},
        query_embedding=vec_a,
    )
    cat_miss = cache.get(
        "What is the expense cap for Travel?",
        "hash_v1",
        "mock:local",
        query_embedding=vec_a,
    )
    assert cat_miss.hit is False

    # Below threshold miss
    vec_far = [0.5, 0.866, 0.0]  # cosine = 0.50
    miss = cache.get("Totally unrelated query", "hash_v1", "mock:local", query_embedding=vec_far)
    assert miss.hit is False

    # Corpus hash change invalidates prior entries
    stale_miss = cache.get("When is a PO required?", "hash_v2", "mock:local", query_embedding=vec_a)
    assert stale_miss.hit is False
    assert cache.count() == 0
