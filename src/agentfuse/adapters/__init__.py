"""Framework adapters for agentfuse."""

from agentfuse.adapters.decorator import (
    current_breaker,
    default_extractor,
    guard,
    guard_tool,
    use_breaker,
)

__all__ = [
    "current_breaker",
    "default_extractor",
    "guard",
    "guard_tool",
    "use_breaker",
]
