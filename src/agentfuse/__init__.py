"""AgentFuse: circuit breaker and token budget guard for LLM agents."""

from agentfuse.adapters.decorator import current_breaker, guard, guard_tool, use_breaker
from agentfuse.alerts.webhook import WebhookAlert
from agentfuse.core.breaker import Breaker, CircuitOpen, State, TripEvent
from agentfuse.core.loops import LoopDetector
from agentfuse.core.pricing import PRICES, Usage, cost_usd

__version__ = "0.1.0"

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
