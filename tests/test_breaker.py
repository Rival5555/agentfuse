"""Tests for the core Breaker state machine and budget guards."""

from __future__ import annotations

import threading

import pytest

from llm_breaker.core.breaker import Breaker, CircuitOpen, State, TripEvent
from llm_breaker.core.loops import LoopDetector
from llm_breaker.core.pricing import Usage

# 1,000 input tokens costs exactly $1.00.
UNIT_PRICES = {"unit": (1_000.0, 0.0)}


class FakeClock:
    """Deterministic monotonic clock for testing cooldown transitions."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_stays_closed_under_budget() -> None:
    breaker = Breaker(max_cost_usd=5.0, soft_ratio=0.8, prices=UNIT_PRICES)
    breaker.before_call()
    breaker.record_usage(Usage(node="plan", model="unit", input_tokens=2_000, output_tokens=0))

    assert breaker.state is State.CLOSED
    assert breaker.degraded is False
    assert breaker.cost_usd == pytest.approx(2.0)
    assert breaker.node_tokens == {"plan": 2_000}


def test_soft_threshold_sets_degraded_without_tripping() -> None:
    breaker = Breaker(max_cost_usd=5.0, soft_ratio=0.8, prices=UNIT_PRICES)
    breaker.record_usage(Usage(node="plan", model="unit", input_tokens=4_000, output_tokens=0))

    assert breaker.state is State.CLOSED
    assert breaker.degraded is True
    assert breaker.cost_usd == pytest.approx(4.0)


def test_cost_cap_trips_breaker() -> None:
    breaker = Breaker(max_cost_usd=5.0, prices=UNIT_PRICES)
    with pytest.raises(CircuitOpen) as exc_info:
        breaker.record_usage(Usage(node="plan", model="unit", input_tokens=5_000, output_tokens=0))

    assert breaker.state is State.OPEN
    assert "cost cap" in exc_info.value.reason


def test_per_node_cap_trips_with_separate_counters() -> None:
    breaker = Breaker(max_cost_usd=100.0, max_node_tokens=1_000, prices=UNIT_PRICES)
    breaker.record_usage(Usage(node="node_a", model="unit", input_tokens=800, output_tokens=0))
    breaker.record_usage(Usage(node="node_b", model="unit", input_tokens=900, output_tokens=0))
    assert breaker.state is State.CLOSED
    assert breaker.node_tokens == {"node_a": 800, "node_b": 900}

    with pytest.raises(CircuitOpen) as exc_info:
        breaker.record_usage(Usage(node="node_a", model="unit", input_tokens=201, output_tokens=0))

    assert breaker.state is State.OPEN
    assert "node_a" in exc_info.value.reason
    assert breaker.node_tokens == {"node_a": 1_001, "node_b": 900}


def test_loop_detection_trips_breaker() -> None:
    breaker = Breaker(loop_detector=LoopDetector(window=10, max_repeats=3))
    breaker.record_tool_call("search", {"q": "same"})
    breaker.record_tool_call("search", {"q": "same"})
    with pytest.raises(CircuitOpen) as exc_info:
        breaker.record_tool_call("search", {"q": "same"})

    assert breaker.state is State.OPEN
    assert exc_info.value.reason.startswith("loop detected:")


def test_open_blocks_until_cooldown_and_half_open_probe_closes() -> None:
    clock = FakeClock(now=100.0)
    breaker = Breaker(
        max_cost_usd=10.0,
        cooldown_s=30.0,
        prices=UNIT_PRICES,
        loop_detector=LoopDetector(window=10, max_repeats=2),
        clock=clock,
    )
    breaker.record_tool_call("fetch", {"id": 1})
    with pytest.raises(CircuitOpen):
        breaker.record_tool_call("fetch", {"id": 1})

    # Blocked before cooldown elapses.
    clock.advance(29.9)
    with pytest.raises(CircuitOpen, match="circuit breaker is open"):
        breaker.before_call()

    # Cooldown elapsed -> transitions to HALF_OPEN.
    clock.advance(0.1)
    breaker.before_call()
    assert breaker.state is State.HALF_OPEN

    # Successful probe closes breaker and resets loop history.
    breaker.record_usage(Usage(node="probe", model="unit", input_tokens=500, output_tokens=0))
    assert breaker.state is State.CLOSED
    assert breaker.loops.recent() == []


def test_half_open_probe_failure_reopens_and_restarts_cooldown() -> None:
    clock = FakeClock(now=10.0)
    breaker = Breaker(
        max_cost_usd=10.0,
        cooldown_s=20.0,
        prices=UNIT_PRICES,
        loop_detector=LoopDetector(window=10, max_repeats=2),
        clock=clock,
    )
    breaker.record_tool_call("fetch", {"id": 1})
    with pytest.raises(CircuitOpen):
        breaker.record_tool_call("fetch", {"id": 1})

    clock.advance(20.0)
    breaker.before_call()
    assert breaker.state is State.HALF_OPEN

    # Probe fails by repeating the same tool call again at t=30.0.
    with pytest.raises(CircuitOpen):
        breaker.record_tool_call("fetch", {"id": 1})
    assert breaker.state is State.OPEN

    # Cooldown restarted at t=30.0, so t=45.0 is still blocked.
    clock.advance(15.0)
    with pytest.raises(CircuitOpen, match="circuit breaker is open"):
        breaker.before_call()

    # At t=50.0 (20s after reopen), transitions back to HALF_OPEN.
    clock.advance(5.0)
    breaker.before_call()
    assert breaker.state is State.HALF_OPEN


def test_on_trip_called_once_with_expected_event() -> None:
    events: list[TripEvent] = []
    breaker = Breaker(
        max_cost_usd=2.0,
        prices=UNIT_PRICES,
        on_trip=events.append,
        run_id="run12345",
    )
    breaker.record_tool_call("lookup", {"k": "v"})

    with pytest.raises(CircuitOpen):
        breaker.record_usage(
            Usage(node="worker", model="unit", input_tokens=2_000, output_tokens=0)
        )

    # Subsequent blocked call must not invoke on_trip again.
    with pytest.raises(CircuitOpen):
        breaker.before_call()

    assert len(events) == 1
    event = events[0]
    assert event.run_id == "run12345"
    assert "cost cap" in event.reason
    assert event.cost_usd == pytest.approx(2.0)
    assert event.node_tokens == {"worker": 2_000}
    assert len(event.recent_calls) == 1


def test_failing_on_trip_does_not_mask_circuit_open() -> None:
    def broken_callback(event: TripEvent) -> None:
        raise RuntimeError("alert backend down")

    breaker = Breaker(max_cost_usd=1.0, prices=UNIT_PRICES, on_trip=broken_callback)
    with pytest.raises(CircuitOpen) as exc_info:
        breaker.record_usage(
            Usage(node="worker", model="unit", input_tokens=1_000, output_tokens=0)
        )

    assert breaker.state is State.OPEN
    assert "cost cap" in exc_info.value.reason


def test_two_breakers_are_isolated() -> None:
    b1 = Breaker(max_cost_usd=1.0, prices=UNIT_PRICES)
    b2 = Breaker(max_cost_usd=1.0, prices=UNIT_PRICES)

    with pytest.raises(CircuitOpen):
        b1.record_usage(Usage(node="n", model="unit", input_tokens=1_000, output_tokens=0))

    assert b1.state is State.OPEN
    assert b2.state is State.CLOSED
    assert b2.cost_usd == 0.0
    assert b2.node_tokens == {}
    b2.before_call()


def test_concurrent_record_usage_accumulates_exact_totals() -> None:
    num_threads = 50
    barrier = threading.Barrier(num_threads)
    breaker = Breaker(max_cost_usd=1_000.0, max_node_tokens=1_000_000, prices=UNIT_PRICES)
    errors: list[BaseException] = []
    errors_lock = threading.Lock()

    def worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            breaker.before_call()
            breaker.record_usage(
                Usage(node="parallel_node", model="unit", input_tokens=1_000, output_tokens=0)
            )
        except BaseException as exc:  # noqa: BLE001
            with errors_lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert errors == []
    assert breaker.state is State.CLOSED
    assert breaker.cost_usd == pytest.approx(50.0)
    assert breaker.node_tokens == {"parallel_node": 50_000}


def test_concurrent_trip_fires_on_trip_once_and_only_raises_circuit_open() -> None:
    num_threads = 20
    barrier = threading.Barrier(num_threads)
    events: list[TripEvent] = []
    events_lock = threading.Lock()

    def on_trip(event: TripEvent) -> None:
        with events_lock:
            events.append(event)

    breaker = Breaker(max_cost_usd=5.0, prices=UNIT_PRICES, on_trip=on_trip)
    completed = 0
    circuit_opens = 0
    unexpected: list[BaseException] = []
    results_lock = threading.Lock()

    def worker() -> None:
        nonlocal completed, circuit_opens
        try:
            barrier.wait(timeout=5.0)
            breaker.before_call()
            breaker.record_usage(
                Usage(node="race", model="unit", input_tokens=1_000, output_tokens=0)
            )
            with results_lock:
                completed += 1
        except CircuitOpen:
            with results_lock:
                circuit_opens += 1
        except BaseException as exc:  # noqa: BLE001
            with results_lock:
                unexpected.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert unexpected == []
    assert completed + circuit_opens == num_threads
    assert circuit_opens >= 15
    assert breaker.state is State.OPEN
    assert len(events) == 1


def test_reentrant_on_trip_inspecting_breaker_does_not_deadlock() -> None:
    seen_states: list[State] = []
    before_call_errors: list[CircuitOpen] = []
    breaker_ref: list[Breaker] = []

    def on_trip(_event: TripEvent) -> None:
        b = breaker_ref[0]
        seen_states.append(b.state)
        try:
            b.before_call()
        except CircuitOpen as exc:
            before_call_errors.append(exc)

    breaker = Breaker(max_cost_usd=1.0, prices=UNIT_PRICES, on_trip=on_trip)
    breaker_ref.append(breaker)

    tripped: list[CircuitOpen] = []

    def trigger() -> None:
        try:
            breaker.record_usage(
                Usage(node="worker", model="unit", input_tokens=1_000, output_tokens=0)
            )
        except CircuitOpen as exc:
            tripped.append(exc)

    worker_thread = threading.Thread(target=trigger, daemon=True)
    worker_thread.start()
    worker_thread.join(timeout=2.0)

    assert not worker_thread.is_alive(), "on_trip deadlocked calling back into breaker"
    assert seen_states == [State.OPEN]
    assert len(before_call_errors) == 1
    assert len(tripped) == 1


def test_already_open_does_not_refire_on_trip_but_half_open_probe_does() -> None:
    clock = FakeClock(now=0.0)
    events: list[TripEvent] = []
    breaker = Breaker(
        max_cost_usd=2.0,
        cooldown_s=10.0,
        prices=UNIT_PRICES,
        on_trip=events.append,
        clock=clock,
    )

    # First transition CLOSED -> OPEN fires on_trip (count = 1).
    with pytest.raises(CircuitOpen):
        breaker.record_usage(Usage(node="n", model="unit", input_tokens=2_000, output_tokens=0))
    assert len(events) == 1

    # Another trip condition hit while already OPEN raises CircuitOpen without re-firing on_trip.
    with pytest.raises(CircuitOpen):
        breaker.record_usage(Usage(node="n", model="unit", input_tokens=1_000, output_tokens=0))
    assert len(events) == 1

    # Cooldown elapses -> HALF_OPEN -> failed probe transitions HALF_OPEN -> OPEN and fires again.
    clock.advance(10.0)
    breaker.before_call()
    assert breaker.state is State.HALF_OPEN
    with pytest.raises(CircuitOpen):
        breaker.record_usage(Usage(node="n", model="unit", input_tokens=100, output_tokens=0))
    assert breaker.state is State.OPEN
    assert len(events) == 2
