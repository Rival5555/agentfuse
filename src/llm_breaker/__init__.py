"""llm-breaker: circuit breaker and token budget guard for LLM agents."""

from llm_breaker.adapters.decorator import current_breaker, guard, guard_tool, use_breaker
from llm_breaker.alerts.webhook import WebhookAlert
from llm_breaker.core.breaker import Breaker, CircuitOpen, State, TripEvent
from llm_breaker.core.loops import LoopDetector
from llm_breaker.core.pricing import PRICES, Usage, cost_usd

__version__ = "0.2.0"

__all__ = [
    "PRICES",
    "Breaker",
    "CircuitOpen",
    "LoopDetector",
    "State",
    "TripEvent",
    "Usage",
    "WebhookAlert",
    "__version__",
    "cost_usd",
    "current_breaker",
    "guard",
    "guard_tool",
    "use_breaker",
]
