"""FastAPI / Starlette ASGI middleware adapter for per-request breakers."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import TYPE_CHECKING

from llm_breaker.adapters.decorator import use_breaker
from llm_breaker.core.breaker import Breaker, CircuitOpen

if TYPE_CHECKING:
    from starlette.requests import Request
    from starlette.types import ASGIApp, Message, Receive, Scope, Send


def _default_breaker_factory(_request: Request) -> Breaker:
    return Breaker()


class LLMBreakerMiddleware:
    """Pure ASGI middleware that binds an isolated ``Breaker`` to each HTTP request.

    Catches ``CircuitOpen`` raised during request handling and responds with
    HTTP 429 JSON ``{"error": "circuit_open", "reason": ...}``.
    """

    def __init__(
        self,
        app: ASGIApp,
        breaker_factory: Callable[[Request], Breaker] | None = None,
    ) -> None:
        """Wrap an ASGI application with per-request circuit breaker enforcement."""
        try:
            import_module("starlette.requests")
            import_module("starlette.responses")
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "LLMBreakerMiddleware requires the 'fastapi' extra. "
                "Install it with: pip install 'llm-breaker[fastapi]'"
            ) from exc

        self.app = app
        self._breaker_factory: Callable[[Request], Breaker] = (
            _default_breaker_factory if breaker_factory is None else breaker_factory
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Process an ASGI scope, binding a request-scoped breaker for HTTP requests."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        from starlette.requests import Request
        from starlette.responses import JSONResponse

        request = Request(scope, receive=receive)
        breaker = self._breaker_factory(request)
        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            with use_breaker(breaker):
                await self.app(scope, receive, send_wrapper)
        except CircuitOpen as exc:
            if response_started:
                raise
            response = JSONResponse(
                {"error": "circuit_open", "reason": exc.reason},
                status_code=429,
            )
            await response(scope, receive, send)
