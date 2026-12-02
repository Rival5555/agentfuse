"""Tests for webhook alert payload formatting and HTTP delivery."""

from __future__ import annotations

import json
import threading
from typing import Any

import httpx

from llm_breaker.alerts.webhook import WebhookAlert, build_payload
from llm_breaker.core.breaker import TripEvent


def _sample_event() -> TripEvent:
    return TripEvent(
        run_id="abc12345",
        reason="cost cap exceeded ($5.0000 >= $5.0000)",
        cost_usd=5.0,
        node_tokens={"planner": 1_200, "worker": 3_800},
        recent_calls=["deadbeef0001"],
    )


def test_build_json_payload() -> None:
    event = _sample_event()
    payload = build_payload(event)

    assert payload == {
        "event": "circuit_breaker_tripped",
        "run_id": "abc12345",
        "reason": "cost cap exceeded ($5.0000 >= $5.0000)",
        "cost_usd": 5.0,
        "node_tokens": {"planner": 1_200, "worker": 3_800},
        "recent_calls": ["deadbeef0001"],
    }


def test_build_slack_payload() -> None:
    event = _sample_event()
    payload = build_payload(event, slack=True)

    assert list(payload.keys()) == ["text"]
    text = payload["text"]
    assert "abc12345" in text
    assert "cost cap exceeded" in text
    assert "$5.0000" in text
    assert "planner=1200" in text
    assert "worker=3800" in text


def test_webhook_successful_post_via_mock_transport() -> None:
    received: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://hooks.example.test/trip"
        received.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        alert = WebhookAlert(
            "https://hooks.example.test/trip",
            background=False,
            client=client,
        )
        alert(_sample_event())

    assert len(received) == 1
    assert received[0]["event"] == "circuit_breaker_tripped"
    assert received[0]["run_id"] == "abc12345"


def test_webhook_background_post_via_mock_transport() -> None:
    done = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        done.set()
        return httpx.Response(200)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        alert = WebhookAlert(
            "https://hooks.example.test/trip",
            background=True,
            client=client,
        )
        alert(_sample_event())
        assert done.wait(timeout=2.0)


def test_webhook_swallows_http_500() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal server error")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        alert = WebhookAlert(
            "https://hooks.example.test/trip",
            background=False,
            client=client,
        )
        alert(_sample_event())


def test_webhook_swallows_connect_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        alert = WebhookAlert(
            "https://hooks.example.test/trip",
            background=False,
            client=client,
        )
        alert(_sample_event())
