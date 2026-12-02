"""Webhook alert dispatcher for circuit breaker trip events."""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict
from typing import Any

import httpx

from llm_breaker.core.breaker import TripEvent

logger = logging.getLogger("llm_breaker")


def build_payload(event: TripEvent, *, slack: bool = False) -> dict[str, Any]:
    """Build a JSON-serializable webhook payload for a ``TripEvent``.

    When ``slack=True``, formats a Slack-compatible ``{"text": ...}`` message.
    Otherwise returns ``{"event": "circuit_breaker_tripped", ...}``.
    """
    if slack:
        nodes = (
            ", ".join(f"{node}={tokens}" for node, tokens in sorted(event.node_tokens.items()))
            or "none"
        )
        text = (
            f"llm-breaker: circuit breaker tripped\n"
            f"- run_id: {event.run_id}\n"
            f"- reason: {event.reason}\n"
            f"- cost_usd: ${event.cost_usd:.4f}\n"
            f"- node_tokens: {nodes}"
        )
        return {"text": text}
    return {"event": "circuit_breaker_tripped", **asdict(event)}


class WebhookAlert:
    """Callable alert handler that POSTs trip events to an HTTP webhook."""

    def __init__(
        self,
        url: str,
        *,
        slack: bool = False,
        timeout: float = 3.0,
        background: bool = True,
        client: httpx.Client | None = None,
    ) -> None:
        """Configure a webhook destination for trip notifications."""
        self.url = url
        self.slack = slack
        self.timeout = timeout
        self.background = background
        self._client = client

    def __call__(self, event: TripEvent) -> None:
        """Dispatch a webhook notification for ``event``, never raising on failure."""
        payload = build_payload(event, slack=self.slack)
        if self.background:
            thread = threading.Thread(target=self._send, args=(payload,), daemon=True)
            thread.start()
        else:
            self._send(payload)

    def _send(self, payload: dict[str, Any]) -> None:
        try:
            if self._client is not None:
                response = self._client.post(self.url, json=payload, timeout=self.timeout)
                response.raise_for_status()
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(self.url, json=payload)
                    response.raise_for_status()
        except Exception:
            logger.exception("llm-breaker: failed to send webhook alert to %s", self.url)
