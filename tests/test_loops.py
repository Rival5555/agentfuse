"""Tests for repetitive tool-call loop detection."""

from __future__ import annotations

import pytest

from llm_breaker.core.loops import LoopDetector, signature


def test_signature_is_stable_and_arg_order_independent() -> None:
    sig1 = signature("search", {"query": "llm-breaker", "limit": 10})
    sig2 = signature("search", {"limit": 10, "query": "llm-breaker"})
    sig3 = signature("search", {"query": "other", "limit": 10})

    assert len(sig1) == 12
    assert sig1 == sig2
    assert sig1 != sig3


def test_identical_call_trips_at_threshold() -> None:
    detector = LoopDetector(window=10, max_repeats=4)
    sig = signature("fetch", {"url": "https://example.com"})

    assert detector.record(sig) is None
    assert detector.record(sig) is None
    assert detector.record(sig) is None
    reason = detector.record(sig)
    assert reason is not None
    assert "4x" in reason


def test_varied_calls_never_trip() -> None:
    detector = LoopDetector(window=20, max_repeats=4)
    for i in range(50):
        assert detector.record(signature("search", {"page": i})) is None


def test_two_cycle_detection() -> None:
    detector = LoopDetector(window=20, max_repeats=4)
    a = signature("read", {"id": 1})
    b = signature("write", {"id": 1})

    seq = [a, b, a, b, a]
    for sig in seq:
        assert detector.record(sig) is None

    reason = detector.record(b)
    assert reason == "call cycle of length 2 repeated 3x"


def test_three_cycle_detection() -> None:
    detector = LoopDetector(window=20, max_repeats=4)
    a = signature("step", {"n": 1})
    b = signature("step", {"n": 2})
    c = signature("step", {"n": 3})

    for sig in [a, b, c, a, b, c, a, b]:
        assert detector.record(sig) is None

    reason = detector.record(c)
    assert reason == "call cycle of length 3 repeated 3x"


def test_window_eviction_prevents_old_calls_from_tripping() -> None:
    detector = LoopDetector(window=4, max_repeats=3)
    target = signature("ping", {"host": "a"})

    assert detector.record(target) is None
    assert detector.record(target) is None
    # Push target out of the 4-item window with distinct calls.
    for i in range(4):
        assert detector.record(signature("other", {"i": i})) is None

    assert detector.record(target) is None
    assert detector.record(target) is None


def test_reset_clears_history() -> None:
    detector = LoopDetector(window=10, max_repeats=3)
    sig = signature("ping", {})

    assert detector.record(sig) is None
    assert detector.record(sig) is None
    detector.reset()
    assert detector.recent() == []
    assert detector.record(sig) is None
    assert detector.record(sig) is None


@pytest.mark.parametrize(
    ("window", "max_repeats"),
    [(0, 4), (-1, 4), (10, 1), (10, 0)],
)
def test_invalid_config_raises_value_error(window: int, max_repeats: int) -> None:
    with pytest.raises(ValueError):
        LoopDetector(window=window, max_repeats=max_repeats)
