"""Tests for the LangGraph / LangChain callback handler adapter."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict
from uuid import uuid4

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult, LLMResult
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from llm_breaker.adapters.langgraph import LLMBreakerCallbackHandler
from llm_breaker.core.breaker import Breaker, CircuitOpen, State
from llm_breaker.core.loops import LoopDetector

UNIT_PRICES = {"unit": (1_000.0, 0.0)}


class FakeLoopingChatModel(BaseChatModel):
    """Deterministic fake chat model with configurable tool calls and token usage."""

    model_name: str = "unit"
    input_tokens: int = 200
    output_tokens: int = 50
    tool_calls_before_stop: int = 10
    _calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-llm-breaker-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._calls += 1
        usage_metadata = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
        }
        if self._calls <= self.tool_calls_before_stop:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "broken_search",
                        "args": {"query": "stuck"},
                        "id": f"call_{self._calls}",
                    }
                ],
                usage_metadata=usage_metadata,
                response_metadata={"model_name": self.model_name},
            )
        else:
            msg = AIMessage(
                content="done",
                usage_metadata=usage_metadata,
                response_metadata={"model_name": self.model_name},
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _build_graph(model: BaseChatModel) -> Any:
    @tool
    def broken_search(query: str) -> str:
        """Always return an empty result, encouraging retries."""
        return f"no results for {query}"

    def agent_node(state: AgentState) -> dict[str, list[BaseMessage]]:
        reply = model.invoke(state["messages"])
        return {"messages": [reply]}

    def tool_node(state: AgentState) -> dict[str, list[BaseMessage]]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        outputs: list[BaseMessage] = []
        for tc in last.tool_calls:
            result = broken_search.invoke(tc["args"])
            outputs.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
        return {"messages": outputs}

    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def test_handler_raises_error_flag_is_enabled() -> None:
    handler = LLMBreakerCallbackHandler(Breaker())
    assert handler.raise_error is True


def test_handler_reads_usage_metadata_and_falls_back_to_llm_output() -> None:
    breaker = Breaker(max_cost_usd=100.0, prices=UNIT_PRICES)
    handler = LLMBreakerCallbackHandler(breaker)

    # 1. usage_metadata path
    run1 = uuid4()
    handler.on_chat_model_start(
        {"name": "unit"},
        [[HumanMessage(content="hi")]],
        run_id=run1,
        metadata={"langgraph_node": "planner"},
    )
    msg = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 1_000, "output_tokens": 200, "total_tokens": 1_200},
        response_metadata={"model_name": "unit"},
    )
    handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]), run_id=run1)

    assert breaker.cost_usd == pytest.approx(1.0)
    assert breaker.node_tokens == {"planner": 1_200}
    assert run1 not in handler._run_nodes

    # 2. llm_output["token_usage"] fallback path (and missing metadata -> "unknown")
    run2 = uuid4()
    handler.on_chat_model_start(
        {"name": "unit"},
        [[HumanMessage(content="hi again")]],
        run_id=run2,
        metadata=None,
    )
    fallback_result = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="ok"))]],
        llm_output={
            "model_name": "unit",
            "token_usage": {"prompt_tokens": 500, "completion_tokens": 100},
        },
    )
    handler.on_llm_end(fallback_result, run_id=run2)

    assert breaker.cost_usd == pytest.approx(1.5)
    assert breaker.node_tokens == {"planner": 1_200, "unknown": 600}
    assert run2 not in handler._run_nodes


def test_stategraph_trips_on_looping_tool() -> None:
    model = FakeLoopingChatModel(input_tokens=100, output_tokens=50, tool_calls_before_stop=20)
    app = _build_graph(model)
    breaker = Breaker(
        max_cost_usd=100.0,
        prices=UNIT_PRICES,
        loop_detector=LoopDetector(window=10, max_repeats=3),
    )
    handler = LLMBreakerCallbackHandler(breaker)

    with pytest.raises(CircuitOpen, match="loop detected"):
        app.invoke(
            {"messages": [HumanMessage(content="find answer")]},
            config={"callbacks": [handler], "recursion_limit": 50},
        )

    assert breaker.state is State.OPEN
    # Stopped on the 3rd identical tool call, well before recursion_limit=50.
    assert model._calls == 3
    assert breaker.node_tokens["agent"] == 450


def test_stategraph_trips_on_cost_cap() -> None:
    model = FakeLoopingChatModel(input_tokens=1_000, output_tokens=0, tool_calls_before_stop=20)
    app = _build_graph(model)
    breaker = Breaker(
        max_cost_usd=2.0,
        prices=UNIT_PRICES,
        loop_detector=LoopDetector(window=20, max_repeats=10),
    )
    handler = LLMBreakerCallbackHandler(breaker)

    with pytest.raises(CircuitOpen, match="cost cap"):
        app.invoke(
            {"messages": [HumanMessage(content="spend budget")]},
            config={"callbacks": [handler], "recursion_limit": 50},
        )

    assert breaker.state is State.OPEN
    assert breaker.cost_usd == pytest.approx(2.0)
    assert breaker.node_tokens["agent"] == 2_000


def test_stategraph_completes_normally_under_budget() -> None:
    model = FakeLoopingChatModel(input_tokens=250, output_tokens=50, tool_calls_before_stop=1)
    app = _build_graph(model)
    breaker = Breaker(max_cost_usd=10.0, prices=UNIT_PRICES)
    handler = LLMBreakerCallbackHandler(breaker)

    result = app.invoke(
        {"messages": [HumanMessage(content="hello")]},
        config={"callbacks": [handler]},
    )

    assert breaker.state is State.CLOSED
    assert result["messages"][-1].content == "done"
    # Two LLM invocations inside "agent": 2 * (250 + 50) = 600 tokens, $0.50 total.
    assert breaker.node_tokens == {"agent": 600}
    assert breaker.cost_usd == pytest.approx(0.5)


def test_dated_response_model_prefers_priced_configured_model() -> None:
    breaker = Breaker(max_cost_usd=5.0)
    handler = LLMBreakerCallbackHandler(breaker)
    run_id = uuid4()

    handler.on_chat_model_start(
        {"name": "ChatOpenAI", "kwargs": {"model_name": "gpt-4o-mini"}},
        [[HumanMessage(content="ping")]],
        run_id=run_id,
        metadata={"langgraph_node": "summarizer", "ls_model_name": "gpt-4o-mini"},
    )
    msg = AIMessage(
        content="pong",
        usage_metadata={"input_tokens": 100_000, "output_tokens": 0, "total_tokens": 100_000},
        response_metadata={"model_name": "gpt-4o-mini-2024-07-18"},
    )
    handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]), run_id=run_id)

    assert breaker.node_tokens == {"summarizer": 100_000}
    assert breaker.cost_usd == pytest.approx(0.015)
