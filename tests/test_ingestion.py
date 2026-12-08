"""Tests for synthetic policy generation, PyMuPDF parsing, chunking, and Chroma ingestion."""

from __future__ import annotations

from pathlib import Path

from scripts.generate_policies import generate_all_policies
from src.config import Settings
from src.ingestion.embeddings import LocalPolicyEmbeddings
from src.ingestion.ingest import compute_corpus_hash, ingest_policies
from src.ingestion.pdf_loader import load_and_chunk_policies


def test_generate_policies_page_counts_and_thresholds(tmp_path: Path) -> None:
    policies_dir = tmp_path / "policies"
    counts = generate_all_policies(policies_dir)

    assert set(counts.keys()) == {"expense_policy.pdf", "gst_guide.pdf", "po_policy.pdf"}
    for pdf_name, page_count in counts.items():
        assert 5 <= page_count <= 8, f"{pdf_name} had {page_count} pages"

    chunks = load_and_chunk_policies(policies_dir, chunk_size=900, chunk_overlap=150)
    assert len(chunks) >= 30

    full_text = "\n".join(c.page_content for c in chunks)
    for expected_token in (
        "₹10,000",
        "₹5,000",
        "₹20,000",
        "₹25,000",
        "₹50,000",
        "₹35,000",
        "0%",
        "5%",
        "12%",
        "18%",
        "28%",
    ):
        assert expected_token in full_text

    for chunk in chunks:
        assert chunk.metadata["doc"] in {"Expense Policy", "GST Guide", "PO Policy"}
        assert str(chunk.metadata["section"]).startswith("Section ")
        assert int(chunk.metadata["page"]) >= 1
        assert str(chunk.metadata["source_file"]).endswith(".pdf")
        assert len(chunk.page_content) <= 900

    # Verify Page 1 document titles are preserved intact (not truncated to orphaned "Policy")
    assert "Corporate Expense & Reimbursement" in chunks[0].page_content


def test_ingest_policies_and_corpus_hash_change(tmp_path: Path) -> None:
    policies_dir = tmp_path / "policies"
    generate_all_policies(policies_dir)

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
    assert res1.chunk_count >= 30
    assert cfg.local_embedder_path.exists()

    # Re-ingest should keep deterministic chunk count without duplicates
    res2 = ingest_policies(settings=cfg, reset_collection=True)
    assert res2.chunk_count == res1.chunk_count
    assert res2.corpus_hash == res1.corpus_hash

    # Modifying a policy PDF alters corpus_hash
    old_hash = compute_corpus_hash(policies_dir)
    po_pdf = policies_dir / "po_policy.pdf"
    po_pdf.write_bytes(po_pdf.read_bytes() + b"\n% test corpus modification")
    new_hash = compute_corpus_hash(policies_dir)
    assert new_hash != old_hash


def test_local_embedder_unfitted_fallback_returns_normalized_vector() -> None:
    embedder = LocalPolicyEmbeddings(model_path=None)
    vec = embedder.embed_query("Purchase Order above ₹10,000")
    assert len(vec) == 1536
    assert any(abs(v) > 0.0 for v in vec)
