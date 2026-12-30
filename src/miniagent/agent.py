"""Core streaming OpenAI-compatible agent loop."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI

from miniagent.config import AgentConfig
from miniagent.tools import TOOLS, execute_tool

DEFAULT_SYSTEM_PROMPT = "You are a helpful coding assistant."


@dataclass(slots=True)
class ThinkingDelta:
    text: str


@dataclass(slots=True)
class ContentDelta:
    text: str


@dataclass(slots=True)
class ToolCallStarted:
    name: str
    arguments: str


@dataclass(slots=True)
class ToolCallFinished:
    name: str
    result: str


AgentEvent = ThinkingDelta | ContentDelta | ToolCallStarted | ToolCallFinished


class MiniAgent:
    """Async streaming agent supporting thinking mode and tool-calling loops."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        client: Any | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.config = config
        self.client = client or AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
        )
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
        ]

    def reset(self, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> None:
        self.messages = [{"role": "system", "content": system_prompt}]

    def _clear_previous_turn_reasoning(self) -> None:
        """Drop reasoning_content from prior user turns to keep context compact."""
        for msg in self.messages:
            if msg.get("role") == "assistant" and "reasoning_content" in msg:
                msg.pop("reasoning_content", None)

    def _build_request_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": self.messages,
            "tools": TOOLS,
            "stream": True,
        }
        if self.config.model_reasoning_effort:
            kwargs["reasoning_effort"] = self.config.model_reasoning_effort
        return kwargs

    async def stream_turn(self, user_input: str) -> AsyncIterator[AgentEvent]:
        """Run one user turn (potentially across multiple tool-calling rounds)."""
        self._clear_previous_turn_reasoning()
        self.messages.append({"role": "user", "content": user_input})

        while True:
            stream = await self.client.chat.completions.create(
                **self._build_request_kwargs()
            )

            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            tool_calls_by_index: dict[int, dict[str, Any]] = {}

            async for chunk in stream:
                if not getattr(chunk, "choices", None):
                    continue
                delta = chunk.choices[0].delta
                if delta is None:
                    continue

                reasoning_piece = getattr(delta, "reasoning_content", None)
                if reasoning_piece:
                    reasoning_parts.append(reasoning_piece)
                    yield ThinkingDelta(reasoning_piece)

                content_piece = getattr(delta, "content", None)
                if content_piece:
                    content_parts.append(content_piece)
                    yield ContentDelta(content_piece)

                delta_tool_calls = getattr(delta, "tool_calls", None)
                if delta_tool_calls:
                    for tc in delta_tool_calls:
                        idx = tc.index if getattr(tc, "index", None) is not None else 0
                        entry = tool_calls_by_index.setdefault(
                            idx,
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if getattr(tc, "id", None):
                            entry["id"] = tc.id
                        if getattr(tc, "type", None):
                            entry["type"] = tc.type
                        fn = getattr(tc, "function", None)
                        if fn is not None:
                            if getattr(fn, "name", None):
                                entry["function"]["name"] += fn.name
                            if getattr(fn, "arguments", None):
                                entry["function"]["arguments"] += fn.arguments

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(content_parts) if content_parts else None,
            }
            if reasoning_parts:
                assistant_msg["reasoning_content"] = "".join(reasoning_parts)

            ordered_tool_calls = [
                tool_calls_by_index[idx] for idx in sorted(tool_calls_by_index)
            ]
            if ordered_tool_calls:
                assistant_msg["tool_calls"] = ordered_tool_calls

            if assistant_msg["content"] is None and not ordered_tool_calls:
                assistant_msg["content"] = ""

            self.messages.append(assistant_msg)

            if not ordered_tool_calls:
                return

            for call in ordered_tool_calls:
                name = call["function"]["name"]
                arguments = call["function"]["arguments"]
                yield ToolCallStarted(name=name, arguments=arguments)
                result = execute_tool(name, arguments)
                yield ToolCallFinished(name=name, result=result)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": result,
                    }
                )
