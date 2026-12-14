"""Token, USD cost, and latency telemetry utilities for PolicyPilot AI."""

from __future__ import annotations

import math
from dataclasses import dataclass

# USD pricing per 1,000,000 tokens (input, output)
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "mock": (0.0, 0.0),
    "cache": (0.0, 0.0),
    "fallback": (0.0, 0.0),
    "guardrail": (0.0, 0.0),
}


def estimate_tokens(text: str) -> int:
    """Estimate token count cleanly (~4 chars per token) when provider metadata is absent."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def calculate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached: bool = False,
) -> float:
    """Compute USD cost for a request; cached/mock/fallback/guardrail responses cost $0.00."""
    if cached:
        return 0.0
    in_rate, out_rate = MODEL_PRICING_PER_1M_USD.get(model, (0.0, 0.0))
    cost = (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0
    return round(cost, 8)


@dataclass(frozen=True)
class TelemetryMetrics:
    """Per-request execution telemetry."""

    latency_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    provider: str
    model: str
    cached: bool = False
    cache_match_type: str = "miss"
    fallback_used: bool = False
