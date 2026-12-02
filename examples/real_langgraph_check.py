"""Manual end-to-end check of LLMBreakerCallbackHandler with a real OpenAI model.

Not part of the automated pytest suite. Exits cleanly with code 0 when
``OPENAI_API_KEY`` is unset.

Usage:
    uv sync --extra examples
    OPENAI_API_KEY=sk-... uv run --extra examples python examples/real_langgraph_check.py
"""

from __future__ import annotations

import os
import sys
from typing import TypedDict

from llm_breaker import Breaker, Usage
from llm_breaker.adapters.langgraph import LLMBreakerCallbackHandler


class _RecordingBreaker(Breaker):
    """Breaker subclass that retains raw Usage records for inspection."""

    def __init__(self) -> None:
        super().__init__(max_cost_usd=0.50)
        self.usages: list[Usage] = []

    def record_usage(self, usage: Usage) -> None:
        self.usages.append(usage)
        super().record_usage(usage)


class _CheckState(TypedDict):
    query: str
    tool_output: str
    answer: str
    usage_metadata_present: bool


def main() -> int:
    """Run one trivial tool and one capped gpt-4o-mini call inside LangGraph."""
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        print("SKIP: OPENAI_API_KEY is not set. Set it to run the live LangGraph check.")
        return 0

    try:
        from langchain_core.messages import HumanMessage
        from langchain_core.runnables import RunnableConfig
        from langchain_core.tools import tool
        from langchain_openai import ChatOpenAI
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        print(
            f"Missing optional dependencies ({exc}). Install them with: uv sync --extra examples",
            file=sys.stderr,
        )
        return 1

    @tool
    def lookup_region_latency(region: str) -> str:
        """Return a canned latency reading for a cloud region."""
        return f"{region}: 18ms p50"

    llm = ChatOpenAI(model="gpt-4o-mini", max_tokens=50, temperature=0)

    def tool_node(state: _CheckState, config: RunnableConfig) -> dict[str, str]:
        observation = lookup_region_latency.invoke({"region": state["query"]}, config=config)
        return {"tool_output": str(observation)}

    def model_node(state: _CheckState, config: RunnableConfig) -> dict[str, object]:
        prompt = f"Summarize this status in under 10 words: {state['tool_output']}"
        ai_msg = llm.invoke([HumanMessage(content=prompt)], config=config)
        usage_meta = getattr(ai_msg, "usage_metadata", None)
        has_usage_meta = bool(usage_meta and usage_meta.get("input_tokens"))
        return {
            "answer": str(ai_msg.content),
            "usage_metadata_present": has_usage_meta,
        }

    builder = StateGraph(_CheckState)
    builder.add_node("tool_step", tool_node)
    builder.add_node("summarizer", model_node)
    builder.add_edge(START, "tool_step")
    builder.add_edge("tool_step", "summarizer")
    builder.add_edge("summarizer", END)
    graph = builder.compile()

    breaker = _RecordingBreaker()
    handler = LLMBreakerCallbackHandler(breaker)

    result = graph.invoke(
        {
            "query": "us-east-1",
            "tool_output": "",
            "answer": "",
            "usage_metadata_present": False,
        },
        config={"callbacks": [handler]},
    )

    seen_nodes = list(breaker.node_tokens.keys()) or ["<none>"]
    in_tokens = sum(u.input_tokens for u in breaker.usages)
    out_tokens = sum(u.output_tokens for u in breaker.usages)
    populated = bool(result["usage_metadata_present"])

    print("=== llm-breaker Live LangGraph Check ===")
    print(f"Model response          : {result['answer']!r}")
    print(f"Node(s) seen            : {', '.join(seen_nodes)}")
    print(f"Tokens recorded         : input={in_tokens}, output={out_tokens}")
    print(f"Cost computed (USD)     : ${breaker.cost_usd:.6f}")
    print(f"usage_metadata populated: {populated}")
    print(f"Tool calls recorded     : {len(breaker.loops.recent())}")

    if not populated or (in_tokens + out_tokens) == 0:
        print(
            "\nWARNING: AIMessage.usage_metadata was NOT populated (or 0 tokens recorded)!\n"
            "llm-breaker relies on usage_metadata / llm_output['token_usage'] to track tokens\n"
            "and USD spend. With this model/provider configuration, llm-breaker WILL UNDER-COUNT\n"
            "budget usage."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
