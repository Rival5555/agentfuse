"""Token usage accounting and model pricing calculations."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TypeAlias

logger = logging.getLogger("llm_breaker")

#: Mapping of model name to (input_usd_per_1m_tokens, output_usd_per_1m_tokens).
PriceTable: TypeAlias = dict[str, tuple[float, float]]

# Default model prices (USD per 1M input/output tokens).
# Model pricing changes frequently; pass your own PriceTable in production.
PRICES: PriceTable = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
}

_WARNED_MODELS: set[str] = set()


@dataclass(frozen=True)
class Usage:
    """Immutable record of token consumption for a single model call."""

    node: str
    model: str
    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        """Return combined input and output token count."""
        return self.input_tokens + self.output_tokens


def cost_usd(usage: Usage, prices: PriceTable | None = None) -> float:
    """Compute the USD cost of a ``Usage`` record.

    For an unknown model, returns ``0.0`` and logs a warning once per model name.
    """
    table = PRICES if prices is None else prices
    rates = table.get(usage.model)
    if rates is None:
        if usage.model not in _WARNED_MODELS:
            _WARNED_MODELS.add(usage.model)
            logger.warning(
                "llm-breaker: unknown model %r in price table; treating cost as $0.00",
                usage.model,
            )
        return 0.0

    input_rate, output_rate = rates
    return (usage.input_tokens * input_rate + usage.output_tokens * output_rate) / 1_000_000.0
