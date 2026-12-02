"""Demo comparing an unguarded vs. llm-breaker-guarded runaway agent loop.

Run with:
    uv run python examples/runaway_agent.py
"""

from __future__ import annotations

from typing import Any

from llm_breaker import (
    PRICES,
    Breaker,
    CircuitOpen,
    LoopDetector,
    TripEvent,
    Usage,
    cost_usd,
    guard,
    guard_tool,
    use_breaker,
)

# Simulated per-turn token counts for a heavy agent prompt with context history.
INPUT_TOKENS_PER_TURN = 40_000
OUTPUT_TOKENS_PER_TURN = 2_000
SIMULATED_SPEND_CAP_USD = 10.00


def simulate_llm_call(prompt: str, *, model: str = "gpt-4o") -> dict[str, Any]:
    """Simulate an LLM response that keeps asking to call the same broken tool."""
    return {
        "model": model,
        "tool_call": {"name": "fetch_order_status", "args": {"order_id": "ORD-404"}},
        "usage": {
            "prompt_tokens": INPUT_TOKENS_PER_TURN,
            "completion_tokens": OUTPUT_TOKENS_PER_TURN,
        },
        "prompt_preview": prompt[:32],
    }


def broken_fetch_order_status(order_id: str) -> str:
    """Broken tool that always returns a retryable error, trapping the agent in a loop."""
    return f"ERROR: temporary timeout looking up {order_id}; please retry"


def run_unguarded() -> tuple[int, float, str]:
    """Run the looping agent with no guard until the simulated spend cap halts it."""
    steps = 0
    total_cost = 0.0
    last_observation = "Check status of order ORD-404."

    while total_cost < SIMULATED_SPEND_CAP_USD:
        steps += 1
        response = simulate_llm_call(last_observation, model="gpt-4o")
        usage = Usage(
            node="agent",
            model="gpt-4o",
            input_tokens=response["usage"]["prompt_tokens"],
            output_tokens=response["usage"]["completion_tokens"],
        )
        total_cost += cost_usd(usage, PRICES)
        last_observation = broken_fetch_order_status(response["tool_call"]["args"]["order_id"])

    return steps, total_cost, f"simulated spend cap (${SIMULATED_SPEND_CAP_USD:.2f})"


@guard("agent", fallback_model="gpt-4o-mini", default_model="gpt-4o")
def guarded_llm_call(prompt: str, *, model: str = "gpt-4o") -> dict[str, Any]:
    """LLM call protected by llm-breaker's @guard decorator."""
    return simulate_llm_call(prompt, model=model)


@guard_tool("fetch_order_status")
def guarded_fetch_order_status(order_id: str) -> str:
    """Tool call protected by llm-breaker's @guard_tool decorator."""
    return broken_fetch_order_status(order_id)


def run_guarded() -> tuple[int, float, str]:
    """Run the exact same looping agent under an llm-breaker Breaker."""
    trip_events: list[TripEvent] = []
    breaker = Breaker(
        max_cost_usd=2.00,
        soft_ratio=0.8,
        loop_detector=LoopDetector(window=20, max_repeats=4),
        on_trip=trip_events.append,
    )

    steps = 0
    last_observation = "Check status of order ORD-404."
    stop_reason = "completed"

    with use_breaker(breaker):
        try:
            while True:
                steps += 1
                response = guarded_llm_call(last_observation, model="gpt-4o")
                order_id = response["tool_call"]["args"]["order_id"]
                last_observation = guarded_fetch_order_status(order_id)
        except CircuitOpen as exc:
            stop_reason = exc.reason

    return steps, breaker.cost_usd, stop_reason


def main() -> None:
    """Execute simulated unguarded vs. guarded runs and print a comparison."""
    u_steps, u_cost, u_reason = run_unguarded()
    g_steps, g_cost, g_reason = run_guarded()
    diff = max(0.0, u_cost - g_cost)

    print("=== Runaway Agent Comparison (Simulated Run — No Real API Calls) ===")
    print(
        f"Unguarded (simulated) : stopped after {u_steps:>2} steps "
        f"| simulated_cost=${u_cost:.4f} | reason={u_reason}"
    )
    print(
        f"Guarded   (simulated) : stopped after {g_steps:>2} steps "
        f"| simulated_cost=${g_cost:.4f} | reason={g_reason}"
    )
    print(f"Simulated cost avoided: ${diff:.4f} (based on synthetic token counts)")


if __name__ == "__main__":
    main()
