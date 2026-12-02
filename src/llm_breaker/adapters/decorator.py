"""Decorator and ContextVar adapters for guarding plain Python functions."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeAlias, TypeVar, cast

from llm_breaker.core.breaker import Breaker
from llm_breaker.core.pricing import Usage

current_breaker: ContextVar[Breaker] = ContextVar("llm_breaker_current_breaker")

Extractor: TypeAlias = Callable[[Any], tuple[int, int]]
_F = TypeVar("_F", bound=Callable[..., Any])


@contextmanager
def use_breaker(breaker: Breaker) -> Iterator[Breaker]:
    """Bind ``breaker`` to ``current_breaker`` for the duration of the block."""
    token = current_breaker.set(breaker)
    try:
        yield breaker
    finally:
        current_breaker.reset(token)


def _extract_usage_counts(usage: Any) -> tuple[int, int]:
    if usage is None:
        return (0, 0)
    if isinstance(usage, Mapping):
        input_tokens = usage.get("input_tokens")
        if input_tokens is None:
            input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("output_tokens")
        if output_tokens is None:
            output_tokens = usage.get("completion_tokens", 0)
        return (int(input_tokens or 0), int(output_tokens or 0))

    input_tokens = getattr(usage, "input_tokens", None)
    if input_tokens is None:
        input_tokens = getattr(usage, "prompt_tokens", 0)
    output_tokens = getattr(usage, "output_tokens", None)
    if output_tokens is None:
        output_tokens = getattr(usage, "completion_tokens", 0)
    return (int(input_tokens or 0), int(output_tokens or 0))


def default_extractor(response: Any) -> tuple[int, int]:
    """Extract ``(input_tokens, output_tokens)`` from common LLM response shapes.

    Supports OpenAI (``prompt_tokens``/``completion_tokens``) and Anthropic
    (``input_tokens``/``output_tokens``) attribute objects as well as dicts
    containing a ``"usage"`` entry.
    """
    if isinstance(response, Mapping):
        usage = response.get("usage")
    else:
        usage = getattr(response, "usage", None)
    return _extract_usage_counts(usage)


def _accepts_model_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    for name, param in params.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if name == "model" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _resolve_model(
    kwargs: dict[str, Any],
    *,
    default_model: str | None,
    fallback_model: str | None,
    degraded: bool,
    accepts_model_kwarg: bool,
) -> str:
    raw_model = kwargs.get("model", default_model)
    if raw_model is None:
        raise TypeError("guard requires a 'model' keyword argument or 'default_model'")
    if not isinstance(raw_model, str):
        raise TypeError(f"model must be a str, got {type(raw_model).__name__}")

    if degraded and fallback_model is not None:
        if "model" in kwargs or accepts_model_kwarg:
            kwargs["model"] = fallback_model
        return fallback_model

    return raw_model


def guard(
    node: str,
    *,
    fallback_model: str | None = None,
    default_model: str | None = None,
    extractor: Extractor = default_extractor,
) -> Callable[[_F], _F]:
    """Decorate a sync or async LLM call with breaker checks and usage tracking."""

    def decorator(fn: _F) -> _F:
        accepts_model = _accepts_model_kwarg(fn)

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                breaker = current_breaker.get()
                breaker.before_call()
                model = _resolve_model(
                    kwargs,
                    default_model=default_model,
                    fallback_model=fallback_model,
                    degraded=breaker.degraded,
                    accepts_model_kwarg=accepts_model,
                )
                response = await fn(*args, **kwargs)
                in_tokens, out_tokens = extractor(response)
                breaker.record_usage(
                    Usage(
                        node=node,
                        model=model,
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                    )
                )
                return response

            return cast(_F, async_wrapper)

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            breaker = current_breaker.get()
            breaker.before_call()
            model = _resolve_model(
                kwargs,
                default_model=default_model,
                fallback_model=fallback_model,
                degraded=breaker.degraded,
                accepts_model_kwarg=accepts_model,
            )
            response = fn(*args, **kwargs)
            in_tokens, out_tokens = extractor(response)
            breaker.record_usage(
                Usage(
                    node=node,
                    model=model,
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                )
            )
            return response

        return cast(_F, sync_wrapper)

    return decorator


def guard_tool(name: str | None = None) -> Callable[[_F], _F]:
    """Decorate a sync or async tool function with circuit and loop checks."""

    def decorator(fn: _F) -> _F:
        tool_name = fn.__name__ if name is None else name

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                breaker = current_breaker.get()
                breaker.before_call()
                breaker.record_tool_call(tool_name, {"args": args, "kwargs": kwargs})
                return await fn(*args, **kwargs)

            return cast(_F, async_wrapper)

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            breaker = current_breaker.get()
            breaker.before_call()
            breaker.record_tool_call(tool_name, {"args": args, "kwargs": kwargs})
            return fn(*args, **kwargs)

        return cast(_F, sync_wrapper)

    return decorator
