# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-01

### Added
- Thread-safe and asyncio-safe per-run `Breaker` state machine (`CLOSED`, `OPEN`, `HALF_OPEN`) with per-run USD spend caps, soft-budget model degradation (`soft_ratio`), per-node token caps, and cooldown/probe recovery.
- Token usage and pricing primitives (`Usage`, `PriceTable`, `PRICES`, `cost_usd`) with one-time warnings for unknown models.
- Sliding-window `LoopDetector` and canonical SHA-1 tool-call `signature` detecting identical repeated tool calls and 2-step / 3-step call cycles.
- Fault-tolerant `WebhookAlert` dispatcher supporting structured JSON and Slack payloads synchronously or on a background daemon thread.
- Sync and async `@guard` and `@guard_tool` decorators with `ContextVar` binding (`use_breaker`, `current_breaker`), automatic fallback model swapping when degraded, and OpenAI/Anthropic usage extraction.
- Pure ASGI `AgentFuseMiddleware` for FastAPI and Starlette (`agentfuse[fastapi]`) returning HTTP 429 JSON on `CircuitOpen`.
- `AgentFuseCallbackHandler` for LangChain and LangGraph (`agentfuse[langgraph]`) tracking per-node token usage and tool-call loops.
