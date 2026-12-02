"""Tests for @guard, @guard_tool, ContextVar binding, and default_extractor."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from llm_breaker.adapters.decorator import (
    current_breaker,
    default_extractor,
    guard,
    guard_tool,
    use_breaker,
)
from llm_breaker.core.breaker import Breaker, CircuitOpen, State
from llm_breaker.core.loops import LoopDetector

UNIT_PRICES = {
    "expensive": (1_000.0, 0.0),  # 1,000 input tokens = $1.00
    "cheap": (100.0, 0.0),  # 1,000 input tokens = $0.10
}


def test_default_extractor_shapes() -> None:
    openai_obj = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40))
    anthropic_obj = SimpleNamespace(usage=SimpleNamespace(input_tokens=200, output_tokens=50))
    openai_dict = {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    anthropic_dict = {"usage": {"input_tokens": 12, "output_tokens": 8}}
    empty_obj = SimpleNamespace()

    assert default_extractor(openai_obj) == (100, 40)
    assert default_extractor(anthropic_obj) == (200, 50)
    assert default_extractor(openai_dict) == (10, 5)
    assert default_extractor(anthropic_dict) == (12, 8)
    assert default_extractor(empty_obj) == (0, 0)


def test_sync_usage_recording() -> None:
    @guard("planner")
    def call_llm(prompt: str, *, model: str) -> dict[str, Any]:
        return {"text": prompt, "usage": {"prompt_tokens": 500, "completion_tokens": 100}}

    breaker = Breaker(max_cost_usd=5.0, prices=UNIT_PRICES)
    with use_breaker(breaker):
        result = call_llm("hi", model="expensive")

    assert result["text"] == "hi"
    assert breaker.cost_usd == pytest.approx(0.5)
    assert breaker.node_tokens == {"planner": 600}


async def test_async_usage_recording() -> None:
    @guard("worker")
    async def call_llm(prompt: str, *, model: str) -> SimpleNamespace:
        return SimpleNamespace(
            text=prompt,
            usage=SimpleNamespace(input_tokens=1_000, output_tokens=250),
        )

    breaker = Breaker(max_cost_usd=5.0, prices=UNIT_PRICES)
    with use_breaker(breaker):
        result = await call_llm("hello", model="expensive")

    assert result.text == "hello"
    assert breaker.cost_usd == pytest.approx(1.0)
    assert breaker.node_tokens == {"worker": 1_250}


def test_fallback_model_swapped_in_when_degraded() -> None:
    seen_models: list[str] = []

    @guard("agent", fallback_model="cheap")
    def call_llm(*, model: str) -> dict[str, Any]:
        seen_models.append(model)
        return {"usage": {"input_tokens": 1_000, "output_tokens": 0}}

    breaker = Breaker(max_cost_usd=2.0, soft_ratio=0.5, prices=UNIT_PRICES)
    with use_breaker(breaker):
        # First call costs $1.00 -> reaches soft_ratio (0.5 * $2.00 = $1.00) -> degraded=True.
        call_llm(model="expensive")
        assert breaker.degraded is True
        # Second call swaps to fallback_model="cheap" ($0.10).
        call_llm(model="expensive")

    assert seen_models == ["expensive", "cheap"]
    assert breaker.cost_usd == pytest.approx(1.1)


def test_open_breaker_blocks_before_wrapped_function_runs() -> None:
    executed = False

    @guard("agent", default_model="expensive")
    def call_llm() -> dict[str, Any]:
        nonlocal executed
        executed = True
        return {"usage": {"input_tokens": 100, "output_tokens": 0}}

    breaker = Breaker(max_cost_usd=1.0, prices=UNIT_PRICES)
    breaker.state = State.OPEN

    with use_breaker(breaker), pytest.raises(CircuitOpen, match="circuit breaker is open"):
        call_llm()

    assert executed is False


def test_missing_model_raises_type_error() -> None:
    @guard("agent")
    def call_llm(prompt: str) -> dict[str, Any]:
        return {"usage": {"input_tokens": 10, "output_tokens": 0}}

    breaker = Breaker(prices=UNIT_PRICES)
    with use_breaker(breaker), pytest.raises(TypeError, match="model"):
        call_llm("hello")


def test_default_model_used_when_kwarg_omitted() -> None:
    @guard("agent", default_model="expensive")
    def call_llm(prompt: str) -> dict[str, Any]:
        return {"text": prompt, "usage": {"input_tokens": 1_000, "output_tokens": 0}}

    breaker = Breaker(max_cost_usd=5.0, prices=UNIT_PRICES)
    with use_breaker(breaker):
        call_llm("hello")

    assert breaker.cost_usd == pytest.approx(1.0)
    assert breaker.node_tokens == {"agent": 1_000}


async def test_guard_tool_trips_on_loop_and_allows_varied_calls() -> None:
    @guard_tool()
    async def fetch_item(item_id: int) -> str:
        return f"item-{item_id}"

    breaker = Breaker(loop_detector=LoopDetector(window=10, max_repeats=3))
    with use_breaker(breaker):
        for i in range(5):
            assert await fetch_item(i) == f"item-{i}"

        assert await fetch_item(99) == "item-99"
        assert await fetch_item(99) == "item-99"
        with pytest.raises(CircuitOpen, match="loop detected"):
            await fetch_item(99)


def test_no_active_breaker_raises_lookup_error() -> None:
    @guard("agent", default_model="expensive")
    def call_llm() -> dict[str, Any]:
        return {"usage": {"input_tokens": 10, "output_tokens": 0}}

    @guard_tool("ping")
    def ping() -> str:
        return "pong"

    with pytest.raises(LookupError):
        current_breaker.get()
    with pytest.raises(LookupError):
        call_llm()
    with pytest.raises(LookupError):
        ping()
