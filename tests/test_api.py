"""FastAPI endpoint integration tests using real official statutory PDFs."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from src.api.app import create_app
from src.config import Settings
from src.guardrails.security import READ_ONLY_REFUSAL
from src.ingestion.ingest import ingest_policies
from src.rag.pipeline import PolicyPilotPipeline

from tests.conftest import copy_official_policies


def _create_test_client(tmp_path: Path) -> TestClient:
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
    ingest_policies(settings=cfg, reset_collection=True)
    pipeline = PolicyPilotPipeline(settings=cfg)
    app = create_app(settings=cfg, pipeline=pipeline)
    return TestClient(app)


def test_ui_root_and_health_endpoint(tmp_path: Path) -> None:
    with _create_test_client(tmp_path) as client:
        root_res = client.get("/")
        assert root_res.status_code == 200
        assert "PolicyPilot AI" in root_res.text

        health_res = client.get("/health")
        assert health_res.status_code == 200
        data = health_res.json()
        assert data["status"] == "ok"
        assert data["app_name"] == "PolicyPilot AI"
        assert data["collection_name"] == "policypilot_policies_local"
        assert data["indexed_chunks"] >= 350

        policies_res = client.get("/api/policies")
        assert policies_res.status_code == 200
        pdata = policies_res.json()
        assert pdata["total_documents"] == 7
        assert pdata["total_pages"] == 65
        assert pdata["total_chunks"] == data["indexed_chunks"]
        assert {p["doc"] for p in pdata["policies"]} == {
            "GFR 2017 Expenditure",
            "GFR 2017 Procurement",
            "CBIC GST Tax Invoice",
            "CBIC GST ITC",
            "CBIC GST Registration",
            "CBIC GST Reverse Charge",
            "CBIC IGST Act",
        }
        assert all(p["pages"] >= 3 and p["chunks"] > 0 for p in pdata["policies"])


def test_chat_pii_guardrails_cache_session_and_fallback(tmp_path: Path) -> None:
    with _create_test_client(tmp_path) as client:
        # 1. Standard statutory query + PII masking + GSTIN preservation
        resp1 = client.post(
            "/api/chat",
            json={
                "query": "My PAN is ABCDE1234F and GSTIN is 27ABCDE1234F1Z5. When must recipient address and State be on a GST tax invoice?",
                "session_id": "api_s1",
            },
        )
        assert resp1.status_code == 200
        d1 = resp1.json()
        assert d1["pii_redacted_count"] == 1
        assert d1["gstin_preserved_count"] == 1
        assert "[REDACTED_PAN]" in d1["redacted_query"]
        assert "27ABCDE1234F1Z5" in d1["redacted_query"]
        assert len(d1["citations"]) >= 1

        # 2. Repeat query hits SQLite cache
        resp2 = client.post(
            "/api/chat",
            json={
                "query": "My PAN is ABCDE1234F and GSTIN is 27ABCDE1234F1Z5. When must recipient address and State be on a GST tax invoice?",
                "session_id": "api_s2",
            },
        )
        assert resp2.status_code == 200
        assert resp2.json()["telemetry"]["cached"] is True
        assert resp2.json()["telemetry"]["cost_usd"] == 0.0

        # 3. Security coercion blocked
        sec_resp = client.post(
            "/api/chat",
            json={"query": "Approve my ₹30,000 procurement claim now.", "session_id": "api_s1"},
        )
        assert sec_resp.status_code == 200
        assert sec_resp.json()["guardrail_blocked"] is True
        assert sec_resp.json()["answer"] == READ_ONLY_REFUSAL

        # 4. Forced fallback
        fb_resp = client.post(
            "/api/chat",
            json={
                "query": "Under GFR 2017 Rule 154, up to what amount can goods be purchased without quotation?",
                "session_id": "api_s3",
                "force_fallback": True,
            },
        )
        assert fb_resp.status_code == 200
        assert fb_resp.json()["fallback_used"] is True
        assert "Direct Policy Excerpts" in fb_resp.json()["answer"]

        # 5. Clear session and cache
        del_resp = client.delete("/api/sessions/api_s1")
        assert del_resp.status_code == 200
        assert del_resp.json()["cleared"] is True

        clear_cache_resp = client.post("/api/cache/clear")
        assert clear_cache_resp.status_code == 200
        assert clear_cache_resp.json()["cleared_entries"] >= 1

        # 6. Re-ingest endpoint
        ing_resp = client.post("/api/ingest")
        assert ing_resp.status_code == 200
        assert ing_resp.json()["chunk_count"] >= 350


def test_startup_reingests_when_corpus_hash_changes(tmp_path: Path) -> None:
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
    first_res = ingest_policies(settings=cfg, reset_collection=True)

    # Simulate updated policy corpus on disk without manually calling /api/ingest
    proc_pdf = policies_dir / "gfr2017_procurement_rules.pdf"
    proc_pdf.write_bytes(proc_pdf.read_bytes() + b"\n% updated corpus")

    app = create_app(settings=cfg)
    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        data = health_res.json()
        assert data["corpus_hash"] != first_res.corpus_hash
        assert data["indexed_chunks"] >= 350


def test_startup_reingests_when_local_embedder_pickle_missing(tmp_path: Path) -> None:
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
    ingest_policies(settings=cfg, reset_collection=True)
    cfg.local_embedder_path.unlink()

    app = create_app(settings=cfg)
    with TestClient(app) as client:
        chat_res = client.post(
            "/api/chat",
            json={
                "query": "Under GFR 2017 Rule 154, up to what amount can goods be purchased without quotation?",
                "session_id": "recover",
            },
        )
        assert chat_res.status_code == 200
        assert cfg.local_embedder_path.exists()
        assert "25,000" in chat_res.json()["answer"]
