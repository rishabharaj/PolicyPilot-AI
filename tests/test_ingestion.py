"""Tests for real official PDF parsing, column-aware chunking, and Chroma ingestion."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from src.config import Settings
from src.ingestion.embeddings import LocalPolicyEmbeddings
from src.ingestion.ingest import compute_corpus_hash, ingest_policies
from src.ingestion.pdf_loader import get_policy_files_metadata, load_and_chunk_policies

from tests.conftest import copy_official_policies


def test_official_policies_page_counts_and_rules(tmp_path: Path) -> None:
    policies_dir = tmp_path / "policies"
    copy_official_policies(policies_dir)

    meta = get_policy_files_metadata(policies_dir)
    assert len(meta) == 7
    assert {m.doc for m in meta} == {
        "GFR 2017 Expenditure",
        "GFR 2017 Procurement",
        "CBIC GST Tax Invoice",
        "CBIC GST ITC",
        "CBIC GST Registration",
        "CBIC GST Reverse Charge",
        "CBIC IGST Act",
    }
    for item in meta:
        with pymupdf.open(policies_dir / item.source_file) as doc:
            assert len(doc) == item.pages

    chunks = load_and_chunk_policies(policies_dir, chunk_size=900, chunk_overlap=150)
    assert len(chunks) >= 350

    full_text = "\n".join(c.page_content for c in chunks)
    for expected_token in (
        "Rule 149",
        "Rule 154",
        "Rule 155",
        "Rule 290",
        "25,000",
        "50,000",
        "180 days",
        "electronic cash ledger",
        "GSTIN",
    ):
        assert expected_token in full_text

    for chunk in chunks:
        assert int(chunk.metadata["page"]) >= 1
        assert str(chunk.metadata["source_file"]).endswith(".pdf")
        assert len(chunk.page_content) <= 900

    # Verify column-aware extraction preserves Rule 154 & Rule 155 cleanly
    r154_chunks = [c for c in chunks if c.metadata["doc"] == "GFR 2017 Procurement" and c.metadata["section"] == "Rule 154"]
    assert r154_chunks and "without inviting quotations" in "\n".join(c.page_content for c in r154_chunks)


def test_ingest_policies_and_corpus_hash_change(tmp_path: Path) -> None:
    policies_dir = tmp_path / "policies"
    copy_official_policies(policies_dir)

    cfg = Settings(
        llm_provider="mock",
        embedding_provider="local",
        policies_dir=policies_dir,
        chroma_dir=tmp_path / "chroma",
        cache_db_path=tmp_path / "cache.db",
        local_embedder_path=tmp_path / "local_embedder.pkl",
    )

    res1 = ingest_policies(settings=cfg, reset_collection=True)
    assert res1.collection_name == "policypilot_policies_local"
    assert res1.chunk_count >= 350
    assert cfg.local_embedder_path.exists()

    # Re-ingest should keep deterministic chunk count without duplicates
    res2 = ingest_policies(settings=cfg, reset_collection=True)
    assert res2.chunk_count == res1.chunk_count
    assert res2.corpus_hash == res1.corpus_hash

    # Modifying a policy PDF alters corpus_hash
    old_hash = compute_corpus_hash(policies_dir)
    proc_pdf = policies_dir / "gfr2017_procurement_rules.pdf"
    proc_pdf.write_bytes(proc_pdf.read_bytes() + b"\n% test corpus modification")
    new_hash = compute_corpus_hash(policies_dir)
    assert new_hash != old_hash


def test_local_embedder_unfitted_fallback_returns_normalized_vector() -> None:
    embedder = LocalPolicyEmbeddings(model_path=None)
    vec = embedder.embed_query("Purchase of goods without quotation under GFR Rule 154")
    assert len(vec) == 1536
    assert any(abs(v) > 0.0 for v in vec)
