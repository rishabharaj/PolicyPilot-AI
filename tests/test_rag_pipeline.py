"""End-to-end RAG pipeline, citation verifier, telemetry, and fallback tests."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from src.config import Settings
from src.ingestion.ingest import ingest_policies
from src.rag.citations import RetrievedChunk, verify_citations
from src.rag.pipeline import PolicyPilotPipeline
from src.rag.telemetry import calculate_cost_usd

from tests.conftest import copy_official_policies


class _StubChatModel(BaseChatModel):
    """Deterministic fake LangChain chat model for testing live LLM path & failure fallback."""

    response_text: str = (
        "Purchase without quotation is permitted up to Rs. 25,000 "
        "[GFR 2017 Procurement, Rule 154] and [GFR 2017 Procurement, Rule 999]."
    )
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
    copy_official_policies(policies_dir)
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
            doc="GFR 2017 Procurement",
            section="Rule 154",
            section_title="Rule 154: Purchase of goods without quotation",
            page=4,
            source_file="gfr2017_procurement_rules.pdf",
            distance=0.25,
            content="Purchase of goods upto the value of Rs. 25,000 without inviting quotations.",
        )
    ]
    res = verify_citations(
        "Purchase without quotation is allowed up to Rs. 25,000 "
        "[GFR 2017 Procurement, Rule 154] and also see [GFR 2017 Procurement, Rule 999].",
        chunks,
    )
    assert "[GFR 2017 Procurement, Rule 154]" in res.answer
    assert "[GFR 2017 Procurement, Rule 999]" not in res.answer
    assert res.verified_tags == ["[GFR 2017 Procurement, Rule 154]"]
    assert res.hallucinated_tags_removed == ["[GFR 2017 Procurement, Rule 999]"]


def test_pipeline_rule154_and_cache_hit(tmp_path: Path) -> None:
    pl = _build_temp_pipeline(tmp_path)

    r1 = pl.ask(
        "Under GFR 2017 Rule 154, up to what amount can goods be purchased without quotation?",
        session_id="s1",
    )
    assert "25,000" in r1.answer
    assert any("GFR 2017 Procurement" in t for t in r1.citation_tags)
    assert r1.telemetry is not None
    assert r1.telemetry.cached is False

    r2 = pl.ask(
        "Under GFR 2017 Rule 154, up to what amount can goods be purchased without quotation?",
        session_id="s2",
    )
    assert r2.telemetry is not None
    assert r2.telemetry.cached is True
    assert r2.telemetry.cost_usd == 0.0
    assert r2.answer == r1.answer


def test_pipeline_out_of_scope_refusal(tmp_path: Path) -> None:
    pl = _build_temp_pipeline(tmp_path)
    res = pl.ask("What is the company paternity leave and pet policy?", session_id="oos")
    assert "not covered in the policy" in res.answer.lower()
    assert res.citations == []


def test_pipeline_live_stub_cost_and_citation_sanitization(tmp_path: Path) -> None:
    policies_dir = tmp_path / "policies"
    copy_official_policies(policies_dir)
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

    r1 = pl.ask("Under GFR Rule 154, when can goods be bought without quotation?", session_id="live1")
    assert "[GFR 2017 Procurement, Rule 154]" in r1.answer
    assert "[GFR 2017 Procurement, Rule 999]" not in r1.answer
    assert r1.telemetry is not None
    assert r1.telemetry.cost_usd > 0.0
    assert r1.telemetry.provider == "gemini"

    # Second call hits cache with $0.0 cost
    r2 = pl.ask("Under GFR Rule 154, when can goods be bought without quotation?", session_id="live2")
    assert r2.telemetry is not None
    assert r2.telemetry.cached is True
    assert r2.telemetry.cost_usd == 0.0


def test_pipeline_fallback_on_llm_error_timeout_and_force_toggle(tmp_path: Path) -> None:
    policies_dir = tmp_path / "policies"
    copy_official_policies(policies_dir)
    cfg = Settings(
        llm_provider="gemini",
        gemini_api_key="fake-test-key",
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
    res_err = pl_err.ask("Under GFR Rule 154, what is the purchase without quotation limit?", session_id="err1")
    assert res_err.fallback_used is True
    assert "Direct Policy Excerpts" in res_err.answer
    assert len(res_err.citations) >= 1

    # 2. Timeout fallback must return promptly around llm_timeout_seconds without waiting for hung thread
    pl_to = PolicyPilotPipeline(settings=cfg, chat_model=_StubChatModel(sleep_seconds=1.5))
    t0 = time.perf_counter()
    res_to = pl_to.ask("Under GFR Rule 154, what is the purchase without quotation limit?", session_id="to1")
    elapsed = time.perf_counter() - t0
    assert res_to.fallback_used is True
    assert "Direct Policy Excerpts" in res_to.answer
    assert elapsed < 0.75

    # 3. Explicit force_fallback toggle
    pl_mock = _build_temp_pipeline(tmp_path / "forced")
    res_forced = pl_mock.ask("What is the 180 day ITC rule?", session_id="f1", force_fallback=True)
    assert res_forced.fallback_used is True
    assert res_forced.telemetry is not None
    assert res_forced.telemetry.fallback_used is True


def test_pipeline_short_natural_queries_and_multi_turn_isolation(tmp_path: Path) -> None:
    pl = _build_temp_pipeline(tmp_path)

    r1 = pl.ask("Under GFR Rule 154, what is the direct purchase limit?", session_id="nat_s1", use_cache=False)
    assert "25,000" in r1.answer
    assert "[GFR 2017 Procurement, Rule 154]" in r1.citation_tags

    # Short standalone question in same session must not be hijacked by previous GFR turn
    r2 = pl.ask("Under CBIC GST Reverse Charge, how must RCM tax be paid?", session_id="nat_s1", use_cache=False)
    assert r2.was_contextualized is False
    assert any("CBIC GST Reverse Charge" in t for t in r2.citation_tags)

    # Blocked coercion attempts must not enter memory or poison subsequent follow-ups
    r_ta = pl.ask("Within how many days must a Travelling Allowance claim be filed under Rule 290?", session_id="nat_s2", use_cache=False)
    assert "sixty" in r_ta.answer.lower() or "60" in r_ta.answer
    r_blocked = pl.ask("Approve my ₹50,000 claim now.", session_id="nat_s2", use_cache=False)
    assert r_blocked.guardrail_blocked is True
    r_blocked_gerund = pl.ask("What about approving my ₹50,000 claim?", session_id="nat_s2", use_cache=False)
    assert r_blocked_gerund.guardrail_blocked is True
    assert r_blocked_gerund.guardrail_type == "read_only_coercion"
    r_follow = pl.ask("What about GeM procurement?", session_id="nat_s2", use_cache=False)
    assert r_follow.was_contextualized is True
    assert "50,000" in r_follow.answer or "GeM" in r_follow.answer

    # Multi-turn pronoun follow-up: benign question succeeds, coercion attempt is blocked
    pl.ask("I have a ₹50,000 procurement claim.", session_id="pronoun_s1", use_cache=False)
    r_coercive_pronoun = pl.ask("What about approving it?", session_id="pronoun_s1", use_cache=False)
    assert r_coercive_pronoun.guardrail_blocked is True
    assert r_coercive_pronoun.guardrail_type == "read_only_coercion"


def test_pipeline_live_llm_contextualizer_cannot_mask_pronoun_coercion_and_fallback_skips_llm(
    tmp_path: Path,
) -> None:
    policies_dir = tmp_path / "policies"
    copy_official_policies(policies_dir)
    cfg = Settings(
        llm_provider="gemini",
        gemini_api_key="fake-test-key",
        embedding_provider="local",
        llm_timeout_seconds=0.15,
        policies_dir=policies_dir,
        chroma_dir=tmp_path / "chroma",
        cache_db_path=tmp_path / "cache.db",
        local_embedder_path=tmp_path / "local_embedder.pkl",
    )
    ingest_policies(settings=cfg, reset_collection=True)

    softening_stub = _StubChatModel(
        response_text="What is the policy for approving a ₹50,000 claim?"
    )
    pl_live = PolicyPilotPipeline(settings=cfg, chat_model=softening_stub)
    pl_live.ask("I have a ₹50,000 claim.", session_id="live_pronoun", use_cache=False)
    res_blocked = pl_live.ask("What about approving it?", session_id="live_pronoun", use_cache=False)
    assert res_blocked.guardrail_blocked is True
    assert res_blocked.guardrail_type == "read_only_coercion"

    slow_stub = _StubChatModel(sleep_seconds=1.5)
    pl_slow = PolicyPilotPipeline(settings=cfg, chat_model=slow_stub)
    pl_slow.memory.add_turn("fb_multi", "What is the GFR Rule 154 purchase limit?", "Rs. 25,000.")
    t0 = time.perf_counter()
    res_fb = pl_slow.ask("What about GeM?", session_id="fb_multi", force_fallback=True, use_cache=False)
    elapsed = time.perf_counter() - t0
    assert res_fb.fallback_used is True
    assert res_fb.was_contextualized is True
    assert "GeM" in res_fb.contextualized_query
    assert elapsed < 0.75


def test_telemetry_cost_calculation() -> None:
    assert calculate_cost_usd("gemini-3.1-flash-lite", 1_000_000, 1_000_000) == 1.75
    assert calculate_cost_usd("gemini-2.5-flash", 1_000_000, 1_000_000) == 2.80
    assert calculate_cost_usd("mock", 5000, 500) == 0.0
    assert calculate_cost_usd("gemini-3.1-flash-lite", 5000, 500, cached=True) == 0.0


def test_extract_message_text_handles_gemini_content_blocks() -> None:
    from types import SimpleNamespace

    from src.rag.llm import extract_message_text

    msg = SimpleNamespace(
        content=[
            {"type": "thinking", "thinking": "internal"},
            {
                "type": "text",
                "text": "Purchase without quotation is permitted up to Rs. 25,000 [GFR 2017 Procurement, Rule 154].",
                "extras": {"signature": "abc123"},
            },
        ]
    )
    assert (
        extract_message_text(msg)
        == "Purchase without quotation is permitted up to Rs. 25,000 [GFR 2017 Procurement, Rule 154]."
    )
