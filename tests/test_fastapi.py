"""Tests for the FastAPI / Starlette ASGI middleware adapter."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from llm_breaker.adapters.decorator import current_breaker, guard, guard_tool
from llm_breaker.adapters.fastapi import LLMBreakerMiddleware
from llm_breaker.core.breaker import Breaker
from llm_breaker.core.loops import LoopDetector

UNIT_PRICES = {"unit": (1_000.0, 0.0)}


def test_middleware_binds_and_resets_breaker_per_request() -> None:
    app = FastAPI()
    app.add_middleware(LLMBreakerMiddleware)

    @app.get("/run-id")
    async def get_run_id() -> dict[str, str]:
        breaker = current_breaker.get()
        return {"run_id": breaker.run_id}

    with TestClient(app) as client:
        r1 = client.get("/run-id")
        r2 = client.get("/run-id")

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["run_id"] != r2.json()["run_id"]

    # ContextVar must be reset once request completes.
    with pytest.raises(LookupError):
        current_breaker.get()


def test_middleware_returns_429_on_cost_cap_trip() -> None:
    def make_breaker(request: Request) -> Breaker:
        budget = float(request.headers.get("x-budget", "1.0"))
        return Breaker(max_cost_usd=budget, prices=UNIT_PRICES)

    app = FastAPI()
    app.add_middleware(LLMBreakerMiddleware, breaker_factory=make_breaker)

    @guard("chat", default_model="unit")
    async def fake_llm(tokens: int) -> dict[str, Any]:
        return {"usage": {"input_tokens": tokens, "output_tokens": 0}}

    @app.post("/chat")
    async def chat(tokens: int = 500) -> dict[str, Any]:
        await fake_llm(tokens)
        breaker = current_breaker.get()
        return {"cost_usd": breaker.cost_usd}

    with TestClient(app) as client:
        ok = client.post("/chat", params={"tokens": 500}, headers={"x-budget": "1.0"})
        assert ok.status_code == 200
        assert ok.json()["cost_usd"] == pytest.approx(0.5)

        tripped = client.post("/chat", params={"tokens": 1_000}, headers={"x-budget": "1.0"})
        assert tripped.status_code == 429
        body = tripped.json()
        assert body["error"] == "circuit_open"
        assert "cost cap" in body["reason"]

        # Next request gets a fresh breaker and succeeds.
        fresh = client.post("/chat", params={"tokens": 500}, headers={"x-budget": "1.0"})
        assert fresh.status_code == 200


def test_middleware_returns_429_on_tool_loop_trip() -> None:
    def make_breaker(_request: Request) -> Breaker:
        return Breaker(loop_detector=LoopDetector(window=10, max_repeats=3))

    app = FastAPI()
    app.add_middleware(LLMBreakerMiddleware, breaker_factory=make_breaker)

    @guard_tool("lookup")
    async def lookup(key: str) -> str:
        return f"val:{key}"

    @app.get("/loop")
    async def run_loop() -> dict[str, str]:
        for _ in range(5):
            await lookup("same")
        return {"status": "done"}

    with TestClient(app) as client:
        resp = client.get("/loop")

    assert resp.status_code == 429
    body = resp.json()
    assert body["error"] == "circuit_open"
    assert body["reason"].startswith("loop detected:")


async def test_middleware_passes_through_non_http_scope() -> None:
    called = False

    async def dummy_app(scope: Any, receive: Any, send: Any) -> None:
        nonlocal called
        called = True

    middleware = LLMBreakerMiddleware(dummy_app)

    async def noop_receive() -> dict[str, Any]:
        return {"type": "lifespan.startup"}

    async def noop_send(message: Any) -> None:
        return None

    await middleware({"type": "lifespan"}, noop_receive, noop_send)
    assert called is True
