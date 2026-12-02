"""Circuit breaker and token/cost budget guard for agent runs."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, NoReturn

from llm_breaker.core.loops import LoopDetector, signature
from llm_breaker.core.pricing import PRICES, PriceTable, Usage, cost_usd

logger = logging.getLogger("llm_breaker")


class State(str, Enum):
    """Lifecycle states of a circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpen(Exception):
    """Raised when the circuit breaker is open or trips during a run."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class TripEvent:
    """Snapshot of run state captured when a circuit breaker trips."""

    run_id: str
    reason: str
    cost_usd: float
    node_tokens: dict[str, int]
    recent_calls: list[str]


class Breaker:
    """Per-run circuit breaker tracking spend, per-node tokens, and tool loops.

    Thread-safe and asyncio-safe: all state transitions, counters, and loop
    detector updates are guarded by an internal ``threading.RLock`` with short,
    synchronous critical sections, and ``on_trip`` callbacks execute after the
    lock is released.
    """

    def __init__(
        self,
        *,
        max_cost_usd: float = 5.0,
        max_node_tokens: int = 200_000,
        soft_ratio: float = 0.8,
        cooldown_s: float = 60.0,
        prices: PriceTable | None = None,
        loop_detector: LoopDetector | None = None,
        on_trip: Callable[[TripEvent], None] | None = None,
        run_id: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create an isolated circuit breaker for a single agent run."""
        self.run_id: str = uuid.uuid4().hex[:8] if run_id is None else run_id
        self.state: State = State.CLOSED
        self.degraded: bool = False
        self.cost_usd: float = 0.0
        self.node_tokens: dict[str, int] = {}
        self.loops: LoopDetector = LoopDetector() if loop_detector is None else loop_detector

        self._max_cost_usd = max_cost_usd
        self._max_node_tokens = max_node_tokens
        self._soft_ratio = soft_ratio
        self._cooldown_s = cooldown_s
        self._prices = prices
        self._on_trip = on_trip
        self._clock = clock
        self._opened_at: float | None = None
        self._lock = threading.RLock()

    @property
    def prices(self) -> PriceTable:
        """Return the active ``PriceTable`` used by this breaker."""
        return PRICES if self._prices is None else self._prices

    def before_call(self) -> None:
        """Check whether a call is allowed to proceed.

        Raises:
            CircuitOpen: If the breaker is open and the cooldown has not elapsed.
        """
        with self._lock:
            if self.state is State.OPEN:
                if (
                    self._opened_at is not None
                    and (self._clock() - self._opened_at) >= self._cooldown_s
                ):
                    self.state = State.HALF_OPEN
                else:
                    raise CircuitOpen("circuit breaker is open")

    def record_usage(self, usage: Usage) -> None:
        """Record model token usage and enforce per-node and cost budgets.

        Raises:
            CircuitOpen: If the per-node token cap or cost cap is reached.
        """
        trip_reason: str | None = None
        trip_event: TripEvent | None = None

        with self._lock:
            self.cost_usd += cost_usd(usage, self._prices)
            node_total = self.node_tokens.get(usage.node, 0) + usage.total_tokens
            self.node_tokens[usage.node] = node_total

            if node_total > self._max_node_tokens:
                trip_reason = (
                    f"node {usage.node!r} token cap exceeded "
                    f"({node_total} > {self._max_node_tokens})"
                )
            elif self.cost_usd >= self._max_cost_usd:
                trip_reason = (
                    f"cost cap exceeded (${self.cost_usd:.4f} >= ${self._max_cost_usd:.4f})"
                )

            if trip_reason is not None:
                trip_event = self._transition_to_open_locked(trip_reason)
            else:
                if self.cost_usd >= self._max_cost_usd * self._soft_ratio:
                    self.degraded = True

                if self.state is State.HALF_OPEN:
                    self.state = State.CLOSED
                    self._opened_at = None
                    self.loops.reset()

        if trip_reason is not None:
            self._finish_trip(trip_reason, trip_event)

    def record_tool_call(self, tool: str, args: Any = None) -> None:
        """Record a tool invocation and trip if a repetitive loop is detected.

        Raises:
            CircuitOpen: If the loop detector flags a repetitive pattern.
        """
        sig = signature(tool, args)
        trip_reason: str | None = None
        trip_event: TripEvent | None = None

        with self._lock:
            reason = self.loops.record(sig)
            if reason is not None:
                trip_reason = f"loop detected: {reason}"
                trip_event = self._transition_to_open_locked(trip_reason)

        if trip_reason is not None:
            self._finish_trip(trip_reason, trip_event)

    def _transition_to_open_locked(self, reason: str) -> TripEvent | None:
        if self.state is State.OPEN:
            return None
        self.state = State.OPEN
        self._opened_at = self._clock()
        return TripEvent(
            run_id=self.run_id,
            reason=reason,
            cost_usd=self.cost_usd,
            node_tokens=dict(self.node_tokens),
            recent_calls=self.loops.recent(),
        )

    def _finish_trip(self, reason: str, event: TripEvent | None) -> NoReturn:
        if event is not None and self._on_trip is not None:
            try:
                self._on_trip(event)
            except Exception:
                logger.exception("llm-breaker: on_trip callback raised an exception")
        raise CircuitOpen(reason)
