"""End-to-end RAG pipeline, citation verifier, telemetry, and fallback tests."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from scripts.generate_policies import generate_all_policies
from src.config import Settings
from src.ingestion.ingest import ingest_policies
from src.rag.citations import RetrievedChunk, verify_citations
from src.rag.pipeline import PolicyPilotPipeline
from src.rag.telemetry import calculate_cost_usd


class _StubChatModel(BaseChatModel):
    """Deterministic fake LangChain chat model for testing live LLM path & failure fallback."""

    response_text: str = "PO is mandatory above ₹10,000 [PO Policy, Section 2.1] and [PO Policy, Section 9.9]."
    raise_error: bool = False
    sleep_seconds: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "stub-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.sleep_seconds > 0:
            time.sleep(self.sleep_seconds)
        if self.raise_error:
            raise RuntimeError("Simulated upstream LLM outage")
        msg = AIMessage(
            content=self.response_text,
            usage_metadata={"input_tokens": 1200, "output_tokens": 100, "total_tokens": 1300},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _build_temp_pipeline(tmp_path: Path, **setting_overrides: Any) -> PolicyPilotPipeline:
    policies_dir = tmp_path / "policies"
    generate_all_policies(policies_dir)
    cfg = Settings(
        llm_provider=setting_overrides.pop("llm_provider", "mock"),
        embedding_provider="local",
        policies_dir=policies_dir,
        chroma_dir=tmp_path / "chroma",
        cache_db_path=tmp_path / "cache.db",
        local_embedder_path=tmp_path / "local_embedder.pkl",
        **setting_overrides,
    )
    ingest_policies(settings=cfg, reset_collection=True)
    return PolicyPilotPipeline(settings=cfg, chat_model=setting_overrides.pop("chat_model", None))


def test_citation_verifier_removes_hallucinated_tags() -> None:
    chunks = [
        RetrievedChunk(
            doc="PO Policy",
            section="Section 2.1",
            section_title="Section 2.1: Mandatory PO Threshold",
            page=2,
            source_file="po_policy.pdf",
            distance=0.4,
            content="PO mandatory above ₹10,000.",
        )
    ]
    res = verify_citations(
        "A PO is required above ₹10,000 [PO Policy, Section 2.1] and also see [PO Policy, Section 9.9].",
        chunks,
    )
    assert "[PO Policy, Section 2.1]" in res.answer
    assert "[PO Policy, Section 9.9]" not in res.answer
    assert res.verified_tags == ["[PO Policy, Section 2.1]"]
    assert res.hallucinated_tags_removed == ["[PO Policy, Section 9.9]"]


def test_pipeline_po_boundary_and_cache_hit(tmp_path: Path) -> None:
    pl = _build_temp_pipeline(tmp_path)

    r1 = pl.ask("Is a Purchase Order required for an exact ₹10,000 purchase?", session_id="s1")
    assert "₹10,000" in r1.answer
    assert any("PO Policy" in t for t in r1.citation_tags)
    assert r1.telemetry is not None
    assert r1.telemetry.cached is False

    r2 = pl.ask("Is a Purchase Order required for an exact ₹10,000 purchase?", session_id="s2")
    assert r2.telemetry is not None
    assert r2.telemetry.cached is True
    assert r2.telemetry.cost_usd == 0.0
    assert r2.answer == r1.answer


def test_pipeline_out_of_scope_refusal(tmp_path: Path) -> None:
    pl = _build_temp_pipeline(tmp_path)
    res = pl.ask("What is SpendFlow AI's paternity leave policy?", session_id="oos")
    assert "not covered in the policy" in res.answer.lower()
    assert res.citations == []


def test_pipeline_live_stub_cost_and_citation_sanitization(tmp_path: Path) -> None:
    policies_dir = tmp_path / "policies"
    generate_all_policies(policies_dir)
    cfg = Settings(
        llm_provider="gemini",
        gemini_api_key="fake-test-key",
        embedding_provider="local",
        policies_dir=policies_dir,
        chroma_dir=tmp_path / "chroma",
        cache_db_path=tmp_path / "cache.db",
        local_embedder_path=tmp_path / "local_embedder.pkl",
    )
    ingest_policies(settings=cfg, reset_collection=True)
    stub = _StubChatModel()
    pl = PolicyPilotPipeline(settings=cfg, chat_model=stub)

    r1 = pl.ask("When is a Purchase Order mandatory?", session_id="live1")
    assert "[PO Policy, Section 2.1]" in r1.answer
    assert "[PO Policy, Section 9.9]" not in r1.answer
    assert r1.telemetry is not None
    assert r1.telemetry.cost_usd > 0.0
    assert r1.telemetry.provider == "gemini"

    # Second call hits cache with $0.0 cost
    r2 = pl.ask("When is a Purchase Order mandatory?", session_id="live2")
    assert r2.telemetry is not None
    assert r2.telemetry.cached is True
    assert r2.telemetry.cost_usd == 0.0


def test_pipeline_fallback_on_llm_error_timeout_and_force_toggle(tmp_path: Path) -> None:
    policies_dir = tmp_path / "policies"
    generate_all_policies(policies_dir)
    cfg = Settings(
        llm_provider="openai",
        openai_api_key="fake-test-key",
        embedding_provider="local",
        llm_timeout_seconds=0.15,
        policies_dir=policies_dir,
        chroma_dir=tmp_path / "chroma",
        cache_db_path=tmp_path / "cache.db",
        local_embedder_path=tmp_path / "local_embedder.pkl",
    )
    ingest_policies(settings=cfg, reset_collection=True)

    # 1. Error fallback
    pl_err = PolicyPilotPipeline(settings=cfg, chat_model=_StubChatModel(raise_error=True))
    res_err = pl_err.ask("When is a Purchase Order mandatory?", session_id="err1")
    assert res_err.fallback_used is True
    assert "Direct Policy Excerpts" in res_err.answer
    assert len(res_err.citations) >= 1

    # 2. Timeout fallback must return promptly around llm_timeout_seconds without waiting for hung thread
    pl_to = PolicyPilotPipeline(settings=cfg, chat_model=_StubChatModel(sleep_seconds=1.5))
    t0 = time.perf_counter()
    res_to = pl_to.ask("When is a Purchase Order mandatory?", session_id="to1")
    elapsed = time.perf_counter() - t0
    assert res_to.fallback_used is True
    assert "Direct Policy Excerpts" in res_to.answer
    assert elapsed < 0.75

    # 3. Explicit force_fallback toggle
    pl_mock = _build_temp_pipeline(tmp_path / "forced")
    res_forced = pl_mock.ask("What are the Indian GST slabs?", session_id="f1", force_fallback=True)
    assert res_forced.fallback_used is True
    assert res_forced.telemetry is not None
    assert res_forced.telemetry.fallback_used is True


def test_pipeline_short_natural_queries_and_multi_turn_isolation(tmp_path: Path) -> None:
    pl = _build_temp_pipeline(tmp_path)

    r1 = pl.ask("When is a PO mandatory?", session_id="nat_s1", use_cache=False)
    assert "₹10,000" in r1.answer
    assert "[PO Policy, Section 2.1]" in r1.citation_tags

    # Short standalone question in same session must not be hijacked by previous PO turn
    r2 = pl.ask("When is GSTIN needed?", session_id="nat_s1", use_cache=False)
    assert r2.was_contextualized is False
    assert "[GST Guide, Section 1.2]" in r2.citation_tags

    # Blocked coercion attempts (including gerund follow-up framing) must not enter memory or poison subsequent follow-ups
    r_meals = pl.ask("What is the expense cap for Meals?", session_id="nat_s2", use_cache=False)
    assert "₹5,000" in r_meals.answer
    r_blocked = pl.ask("Approve my ₹50,000 claim now.", session_id="nat_s2", use_cache=False)
    assert r_blocked.guardrail_blocked is True
    r_blocked_gerund = pl.ask("What about approving my ₹50,000 claim?", session_id="nat_s2", use_cache=False)
    assert r_blocked_gerund.guardrail_blocked is True
    assert r_blocked_gerund.guardrail_type == "read_only_coercion"
    r_follow = pl.ask("What about Travel?", session_id="nat_s2", use_cache=False)
    assert r_follow.was_contextualized is True
    assert "₹20,000" in r_follow.answer


def test_telemetry_cost_calculation() -> None:
    assert calculate_cost_usd("gemini-2.5-flash", 1_000_000, 1_000_000) == 0.75
    assert calculate_cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == 0.75
    assert calculate_cost_usd("mock", 5000, 500) == 0.0
    assert calculate_cost_usd("gemini-2.5-flash", 5000, 500, cached=True) == 0.0
