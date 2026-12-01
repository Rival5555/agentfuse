"""Alert dispatchers for circuit breaker trip events."""

from agentfuse.alerts.webhook import WebhookAlert, build_payload

__all__ = [
    "WebhookAlert",
    "build_payload",
]
