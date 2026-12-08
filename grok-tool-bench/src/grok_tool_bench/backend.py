import json
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import httpx
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from .cases import Case, StructuredOrder, Suite


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str

    def wire(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass
class Turn:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    ttft_ms: float | None = None
    total_ms: float = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


async def collect(chunks: AsyncIterable[ChatCompletionChunk], start: float) -> Turn:
    turn = Turn()
    parts: dict[int, list[str]] = {}
    text = []
    async for chunk in chunks:
        if chunk.usage:
            turn.prompt_tokens = chunk.usage.prompt_tokens
            turn.completion_tokens = chunk.usage.completion_tokens
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.finish_reason:
            turn.finish_reason = choice.finish_reason
        delta = choice.delta
        text.append(delta.content or "")
        has_tool_output = False
        for item in delta.tool_calls or ():
            fragment = parts.setdefault(item.index, ["", "", ""])
            fragment[0] += item.id or ""
            if item.function:
                fragment[1] += item.function.name or ""
                fragment[2] += item.function.arguments or ""
                has_tool_output |= bool(item.function.name or item.function.arguments)
        if turn.ttft_ms is None and (delta.content or has_tool_output):
            turn.ttft_ms = (perf_counter() - start) * 1000
    turn.total_ms = (perf_counter() - start) * 1000
    turn.text = "".join(text)
    turn.calls = [ToolCall(*parts[index]) for index in sorted(parts)]
    return turn


class XAIBackend:
    def __init__(self, api_key: str, http_client: httpx.AsyncClient | None = None):
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://api.x.ai/v1",
            timeout=120.0,
            max_retries=0,
            http_client=http_client,
        )

    async def complete(self, model: str, case: Case, messages: list[dict]) -> Turn:
        options: dict[str, Any] = {}
        if case.tools:
            options["tools"] = [tool.definition() for tool in case.tools]
            options["parallel_tool_calls"] = case.suite is Suite.parallel
        if case.suite is Suite.schema:
            options["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_order",
                    "strict": True,
                    "schema": StructuredOrder.model_json_schema(),
                },
            }
        start = perf_counter()
        stream = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},
            **options,
        )
        async with stream:
            return await collect(stream, start)

    async def close(self) -> None:
        await self.client.close()


class MockBackend:
    async def complete(self, model: str, case: Case, messages: list[dict]) -> Turn:
        if case.expected_output is not None:
            return Turn(text=json.dumps(case.expected_output), finish_reason="stop")
        calls = case.expected_calls
        if case.recovery and len(messages) == 1:
            calls = (case.recovery.first_call,)
        return Turn(
            calls=[
                ToolCall(f"mock-{index}", call.name, json.dumps(call.arguments))
                for index, call in enumerate(calls)
            ],
            finish_reason="tool_calls",
        )
