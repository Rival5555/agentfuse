"""LangGraph / LangChain callback handler adapter for llm-breaker."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from uuid import UUID

from llm_breaker.core.breaker import Breaker
from llm_breaker.core.pricing import PriceTable, Usage

try:
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import ChatGeneration, LLMResult
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "LLMBreakerCallbackHandler requires the 'langgraph' extra. "
        "Install it with: pip install 'llm-breaker[langgraph]'"
    ) from exc


def _extract_start_model(
    serialized: Mapping[str, Any] | None,
    metadata: Mapping[str, Any] | None,
    kwargs: Mapping[str, Any],
) -> str | None:
    invocation_params = kwargs.get("invocation_params")
    if isinstance(invocation_params, Mapping):
        for key in ("model_name", "model"):
            val = invocation_params.get(key)
            if isinstance(val, str) and val:
                return val

    if metadata:
        for key in ("ls_model_name", "model_name", "model"):
            val = metadata.get(key)
            if isinstance(val, str) and val:
                return val

    if serialized:
        ser_kwargs = serialized.get("kwargs")
        if isinstance(ser_kwargs, Mapping):
            for key in ("model_name", "model"):
                val = ser_kwargs.get(key)
                if isinstance(val, str) and val:
                    return val
        name = serialized.get("name")
        if isinstance(name, str) and name:
            return name

    return None


def _select_model(
    start_model: str | None,
    response_model: str | None,
    prices: PriceTable,
) -> str:
    if start_model is not None and start_model in prices:
        return start_model
    if response_model is not None and response_model in prices:
        return response_model
    return response_model or start_model or "unknown"


def _extract_llm_result_usage(response: LLMResult) -> tuple[int, int, str | None]:
    total_in = 0
    total_out = 0
    found_usage = False
    model: str | None = None

    for gen_list in response.generations:
        for gen in gen_list:
            if isinstance(gen, ChatGeneration):
                msg = gen.message
                resp_meta = getattr(msg, "response_metadata", None)
                if model is None and isinstance(resp_meta, Mapping):
                    for key in ("model_name", "model"):
                        val = resp_meta.get(key)
                        if isinstance(val, str) and val:
                            model = val
                            break

                usage_meta = getattr(msg, "usage_metadata", None)
                if isinstance(usage_meta, Mapping):
                    found_usage = True
                    total_in += int(usage_meta.get("input_tokens", 0) or 0)
                    total_out += int(usage_meta.get("output_tokens", 0) or 0)

    llm_output = response.llm_output
    if isinstance(llm_output, Mapping):
        if model is None:
            for key in ("model_name", "model"):
                val = llm_output.get(key)
                if isinstance(val, str) and val:
                    model = val
                    break

        if not found_usage:
            token_usage = llm_output.get("token_usage")
            if isinstance(token_usage, Mapping):
                in_tok = token_usage.get("input_tokens")
                if in_tok is None:
                    in_tok = token_usage.get("prompt_tokens", 0)
                out_tok = token_usage.get("output_tokens")
                if out_tok is None:
                    out_tok = token_usage.get("completion_tokens", 0)
                total_in = int(in_tok or 0)
                total_out = int(out_tok or 0)

    return total_in, total_out, model


class LLMBreakerCallbackHandler(BaseCallbackHandler):
    """LangChain/LangGraph callback handler enforcing a ``Breaker`` per run.

    Sets ``raise_error = True`` so ``CircuitOpen`` propagates out of LangChain's
    callback manager and halts execution immediately.
    """

    raise_error: bool = True

    def __init__(self, breaker: Breaker) -> None:
        """Bind the callback handler to a per-run ``Breaker``."""
        super().__init__()
        self.breaker = breaker
        self._run_nodes: dict[UUID, str] = {}
        self._run_models: dict[UUID, str] = {}

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Check breaker state and remember the active LangGraph node for ``run_id``."""
        self.breaker.before_call()
        node = str(metadata.get("langgraph_node", "unknown")) if metadata else "unknown"
        self._run_nodes[run_id] = node
        model = _extract_start_model(serialized, metadata, kwargs)
        if model is not None:
            self._run_models[run_id] = model

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Record token usage for the finished model call and clean up ``run_id`` state."""
        node = self._run_nodes.pop(run_id, "unknown")
        start_model = self._run_models.pop(run_id, None)
        input_tokens, output_tokens, response_model = _extract_llm_result_usage(response)
        model = _select_model(start_model, response_model, self.breaker.prices)
        self.breaker.record_usage(
            Usage(
                node=node,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Clean up tracked state if an LLM invocation errors out."""
        self._run_nodes.pop(run_id, None)
        self._run_models.pop(run_id, None)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Check breaker state and feed tool invocation into the loop detector."""
        self.breaker.before_call()
        tool_name = str(serialized.get("name") or "unknown") if serialized else "unknown"
        self.breaker.record_tool_call(tool_name, input_str)
