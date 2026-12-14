"""Tests for configuration, provider isolation, and PII-redacting logging."""

from __future__ import annotations

import logging

import pytest
from src.config import Settings
from src.logging_config import PIIRedactingLogFilter, configure_logging
from src.rag.telemetry import calculate_cost_usd


def test_default_gemini_model_and_pricing() -> None:
    cfg = Settings.model_validate({})
    assert cfg.gemini_model == "gemini-3.1-flash-lite"
    assert cfg.gemini_embedding_model == "gemini-embedding-001"
    # $0.25/1M input + $1.50/1M output
    cost = calculate_cost_usd("gemini-3.1-flash-lite", input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == 1.75


def test_provider_fallback_when_keys_missing() -> None:
    cfg = Settings(
        llm_provider="gemini",
        embedding_provider="gemini",
        gemini_api_key="",
        allow_mock_fallback=True,
    )
    assert cfg.effective_llm_provider == "mock"
    assert cfg.effective_embedding_provider == "local"
    assert cfg.get_chroma_collection_name() == "policypilot_policies_local"


def test_provider_strict_mode_raises_without_key() -> None:
    cfg = Settings(
        llm_provider="gemini",
        embedding_provider="gemini",
        gemini_api_key="",
        allow_mock_fallback=False,
    )
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        _ = cfg.effective_llm_provider
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        _ = cfg.effective_embedding_provider


def test_chroma_collection_isolation_names() -> None:
    cfg = Settings(gemini_api_key="g-key")
    assert cfg.get_chroma_collection_name("gemini") == "policypilot_policies_gemini"
    assert cfg.get_chroma_collection_name("local") == "policypilot_policies_local"


def test_pii_redacting_log_filter_masks_pan_and_aadhaar_but_keeps_gstin(caplog) -> None:
    configure_logging("INFO")
    logger = logging.getLogger("policypilot.test_pii")
    pii_filter = PIIRedactingLogFilter()
    caplog.handler.addFilter(pii_filter)
    try:
        with caplog.at_level(logging.INFO, logger="policypilot.test_pii"):
            logger.info(
                "User PAN %s, Aadhaar %s, Vendor GSTIN %s",
                "PQRSX5678K",
                "2345 6789 0123",
                "27ABCDE1234F1Z5",
            )
            logger.info({"pan": "ZYXWV9876A", "aadhaar": "1234-5678-9012"})
    finally:
        caplog.handler.removeFilter(pii_filter)

    joined = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "PQRSX5678K" not in joined
    assert "ZYXWV9876A" not in joined
    assert "2345 6789 0123" not in joined
    assert "1234-5678-9012" not in joined
    assert "[REDACTED_PAN]" in joined
    assert "[REDACTED_AADHAAR]" in joined
    assert "27ABCDE1234F1Z5" in joined


def test_pii_redacting_log_filter_masks_exception_args_and_tracebacks() -> None:
    import io

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(PIIRedactingLogFilter())

    logger = logging.getLogger("policypilot.test_pii_exc")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.INFO)

    try:
        raise ValueError("Leak check PAN PQRSX5678K Aadhaar 2345 6789 0123 GSTIN 27ABCDE1234F1Z5")
    except ValueError as exc:
        logger.info("Exception arg: %s", exc)
        logger.exception("Traceback check:")

    output = stream.getvalue()
    assert "PQRSX5678K" not in output
    assert "2345 6789 0123" not in output
    assert "[REDACTED_PAN]" in output
    assert "[REDACTED_AADHAAR]" in output
    assert "27ABCDE1234F1Z5" in output
