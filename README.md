# agentfuse

> A fuse for your agents. It trips when they loop or overspend, so you don't wake up to a surprise API bill.

`agentfuse` is a lightweight, framework-agnostic circuit breaker and token budget guard for LLM agents. It tracks per-run spend and per-node token usage, detects repetitive tool-call loops, downgrades to a cheaper fallback model on a soft threshold, and trips with an optional webhook alert on hard limits.

## Installation

```bash
# Core library (only depends on httpx)
uv add agentfuse

# Optional adapters
uv add "agentfuse[fastapi]"
uv add "agentfuse[langgraph]"
```

## Quickstart

### Decorators (`@guard` and `@guard_tool`)

```python
from agentfuse import (
    Breaker,
    CircuitOpen,
    WebhookAlert,
    guard,
    guard_tool,
    use_breaker,
)


@guard("planner", fallback_model="gpt-4o-mini")
def call_llm(prompt: str, *, model: str = "gpt-4o") -> dict:
    # Return any OpenAI/Anthropic response object or dict with a "usage" key.
    ...


@guard_tool()
def search_docs(query: str) -> str: ...


breaker = Breaker(
    max_cost_usd=5.0,
    max_node_tokens=200_000,
    soft_ratio=0.8,
    on_trip=WebhookAlert("https://hooks.slack.com/services/...", slack=True),
)

with use_breaker(breaker):
    try:
        reply = call_llm("Summarize Q4 metrics", model="gpt-4o")
        docs = search_docs("Q4 revenue")
    except CircuitOpen as exc:
        print(f"Agent halted: {exc.reason} (spent ${breaker.cost_usd:.4f})")
```

### FastAPI Middleware

```python
from fastapi import FastAPI
from starlette.requests import Request

from agentfuse import Breaker
from agentfuse.adapters.fastapi import AgentFuseMiddleware


def breaker_for_request(request: Request) -> Breaker:
    return Breaker(max_cost_usd=1.0)


app = FastAPI()
app.add_middleware(AgentFuseMiddleware, breaker_factory=breaker_for_request)
# Any CircuitOpen raised in a route returns HTTP 429:
# {"error": "circuit_open", "reason": "..."}
```

### LangGraph Callback Handler

```python
from agentfuse import Breaker
from agentfuse.adapters.langgraph import AgentFuseCallbackHandler

breaker = Breaker(max_cost_usd=2.0)
handler = AgentFuseCallbackHandler(breaker)

result = graph.invoke(
    {"messages": [("user", "Investigate the outage")]},
    config={"callbacks": [handler]},
)
```

## Behavior

| Signal | Threshold / Condition | Response |
| --- | --- | --- |
| **Soft budget warning** | `cost_usd >= max_cost_usd * soft_ratio` | Sets `breaker.degraded = True`; `@guard(..., fallback_model=...)` swaps to the cheaper fallback model |
| **Hard cost cap** | `cost_usd >= max_cost_usd` | Transitions to `OPEN`, invokes `on_trip(TripEvent)`, raises `CircuitOpen` |
| **Per-node token cap** | `node_tokens[node] > max_node_tokens` | Transitions to `OPEN`, invokes `on_trip(TripEvent)`, raises `CircuitOpen` |
| **Identical tool loop** | Same tool + args repeated `>= max_repeats` times in sliding `window` | Transitions to `OPEN`, invokes `on_trip(TripEvent)`, raises `CircuitOpen` |
| **Cyclic tool loop** | 2-call or 3-call sequence repeated 3x consecutively | Transitions to `OPEN`, invokes `on_trip(TripEvent)`, raises `CircuitOpen` |
| **Call while open** | `state == OPEN` and elapsed `< cooldown_s` | Immediately raises `CircuitOpen("circuit breaker is open")` before running the call |
| **Cooldown elapsed** | `state == OPEN` and elapsed `>= cooldown_s` | Transitions to `HALF_OPEN` and allows one probe call |
| **Half-open probe succeeds** | Probe call finishes without tripping | Transitions back to `CLOSED` and resets `LoopDetector` |
| **Half-open probe fails** | Probe call trips any guard | Reopens to `OPEN`, restarts cooldown, invokes `on_trip`, raises `CircuitOpen` |

## Example

Run the offline runaway-agent demo comparing an unguarded agent against an `agentfuse`-guarded one:

```bash
uv run python examples/runaway_agent.py
```

## Development

```bash
# Install dependencies (including dev tools and adapter extras)
uv sync

# Run tests
uv run pytest -q

# Lint and format check
uv run ruff check .
uv run ruff format --check .

# Strict type checking
uv run mypy src
```
