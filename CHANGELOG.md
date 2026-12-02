# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-02

### Changed (**BREAKING**)
- Aligned the Python import package, adapter class names, logger name, and documentation with the PyPI distribution name `llm-breaker`. No compatibility shim or deprecated aliases are provided.
- Updated `LLMBreakerCallbackHandler` to prefer the configured priced model name over dated provider response snapshots (e.g., `gpt-4o-mini` over `gpt-4o-mini-2024-07-18`).

### Migrating from 0.1.0
- **Import package:** `agentfuse` -> `llm_breaker`
- **FastAPI middleware:** `AgentFuseMiddleware` -> `LLMBreakerMiddleware`
- **LangGraph callback handler:** `AgentFuseCallbackHandler` -> `LLMBreakerCallbackHandler`
- **Logger name:** `"agentfuse"` -> `"llm_breaker"` (and log/warning prefixes changed to `llm-breaker:`)

Before (`0.1.0`):

```python
import logging
from agentfuse import Breaker, guard, guard_tool, use_breaker
from agentfuse.adapters.fastapi import AgentFuseMiddleware
from agentfuse.adapters.langgraph import AgentFuseCallbackHandler

logging.getLogger("agentfuse").setLevel(logging.INFO)
```

After (`0.2.0`):

```python
import logging
from llm_breaker import Breaker, guard, guard_tool, use_breaker
from llm_breaker.adapters.fastapi import LLMBreakerMiddleware
from llm_breaker.adapters.langgraph import LLMBreakerCallbackHandler

logging.getLogger("llm_breaker").setLevel(logging.INFO)
```

## [0.1.0] - 2026-12-01

### Added
- Thread-safe and asyncio-safe per-run `Breaker` state machine (`CLOSED`, `OPEN`, `HALF_OPEN`) with per-run USD spend caps, soft-budget model degradation (`soft_ratio`), per-node token caps, and cooldown/probe recovery.
- Token usage and pricing primitives (`Usage`, `PriceTable`, `PRICES`, `cost_usd`) with one-time warnings for unknown models.
- Sliding-window `LoopDetector` and canonical SHA-1 tool-call `signature` detecting identical repeated tool calls and 2-step / 3-step call cycles.
- Fault-tolerant `WebhookAlert` dispatcher supporting structured JSON and Slack payloads synchronously or on a background daemon thread.
- Sync and async `@guard` and `@guard_tool` decorators with `ContextVar` binding (`use_breaker`, `current_breaker`), automatic fallback model swapping when degraded, and OpenAI/Anthropic usage extraction.
- Pure ASGI FastAPI/Starlette middleware (`llm-breaker[fastapi]`) returning HTTP 429 JSON on `CircuitOpen`.
- LangChain/LangGraph callback handler (`llm-breaker[langgraph]`) tracking per-node token usage and tool-call loops.

[0.2.0]: https://github.com/Rival5555/llm-breaker/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Rival5555/llm-breaker/releases/tag/v0.1.0
