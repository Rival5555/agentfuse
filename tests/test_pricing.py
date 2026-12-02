"""Tests for token usage accounting and pricing."""

from __future__ import annotations

import logging

import pytest

from llm_breaker.core import pricing
from llm_breaker.core.pricing import PRICES, Usage, cost_usd

TEST_PRICES = {
    "test-model": (1_000.0, 2_000.0),  # 1,000 input tokens = $1.00
}


def test_usage_total_tokens() -> None:
    usage = Usage(node="planner", model="gpt-4o", input_tokens=120, output_tokens=30)
    assert usage.total_tokens == 150


def test_cost_known_default_model() -> None:
    assert "gpt-4o" in PRICES
    assert "gpt-4o-mini" in PRICES
    usage = Usage(node="agent", model="gpt-4o", input_tokens=1_000_000, output_tokens=500_000)
    # 1M * $2.50 + 0.5M * $10.00 = $7.50
    assert cost_usd(usage) == pytest.approx(7.50)


def test_cost_custom_price_table() -> None:
    usage = Usage(node="agent", model="test-model", input_tokens=1_000, output_tokens=500)
    # 1,000 * $1000/1M + 500 * $2000/1M = $1.00 + $1.00 = $2.00
    assert cost_usd(usage, prices=TEST_PRICES) == pytest.approx(2.00)


def test_unknown_model_returns_zero_and_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model_name = "mystery-llm-v99"
    pricing._WARNED_MODELS.discard(model_name)

    usage = Usage(node="agent", model=model_name, input_tokens=5_000, output_tokens=1_000)
    with caplog.at_level(logging.WARNING, logger="llm_breaker"):
        first = cost_usd(usage, prices=TEST_PRICES)
        second = cost_usd(usage, prices=TEST_PRICES)

    assert first == 0.0
    assert second == 0.0
    warnings = [r for r in caplog.records if model_name in r.getMessage()]
    assert len(warnings) == 1
