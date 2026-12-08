import asyncio
import json
from copy import deepcopy

import httpx
import pytest
from typer.testing import CliRunner

from grok_tool_bench.backend import MockBackend, ToolCall, Turn, XAIBackend
from grok_tool_bench.cases import Suite, cases
from grok_tool_bench.cli import app
from grok_tool_bench.runner import evaluate


@pytest.mark.parametrize("case", cases(), ids=lambda case: case.id)
def test_reference_fixtures(case):
    outcome = asyncio.run(evaluate(MockBackend(), "fixture", case, mock=True))
    assert outcome.passed
    assert outcome.schema_pass
    assert outcome.arguments_correct == outcome.arguments_scored
    assert outcome.total_ms is None
    assert outcome.token_total("prompt_tokens") is None
    if case.recovery:
        assert outcome.recovered is True
        assert outcome.fixture_error == case.recovery.code
        assert len(outcome.turns) == 2
    if case.suite is Suite.context:
        assert 70_000 < case.context_words
        assert 0.45 < case.prompt.index("ACTIVE ROUTING RECORD.") / len(case.prompt) < 0.55


class FixedBackend:
    def __init__(self, turn):
        self.turn = turn

    async def complete(self, model, case, messages):
        return self.turn


@pytest.mark.parametrize("invalid", ["extra", "missing", "enum", "short", "duplicate", "type"])
def test_invalid_nested_output(invalid):
    case = next(case for case in cases() if case.suite is Suite.schema)
    output = deepcopy(case.expected_output)
    shipment = output["envelope"]["shipment"]
    contact = shipment["controls"]["contact"]
    if invalid == "extra":
        contact["surprise"] = None
    elif invalid == "missing":
        del contact["destination"]
    elif invalid == "enum":
        contact["channel"] = "push"
    elif invalid == "short":
        shipment["items"].pop()
    elif invalid == "type":
        shipment["items"][0] = 12
    encoded = json.dumps(output)
    if invalid == "duplicate":
        encoded = encoded.replace('"channel": "email"', '"channel": "sms", "channel": "email"')
    outcome = asyncio.run(evaluate(FixedBackend(Turn(text=encoded)), "fixture", case))
    assert not outcome.schema_pass
    assert not outcome.passed


def test_valid_schema_with_incorrect_values():
    case = next(case for case in cases() if case.suite is Suite.schema)
    output = deepcopy(case.expected_output)
    output["envelope"]["shipment"]["items"].reverse()
    outcome = asyncio.run(evaluate(FixedBackend(Turn(text=json.dumps(output))), "fixture", case))
    assert outcome.schema_pass
    assert not outcome.passed


@pytest.mark.parametrize(
    "wrong", ['{"postal":"02910","grams":true}', "{", '{"postal":"02910","grams":1,"grams":820}']
)
def test_argument_validation(wrong):
    case = cases()[0]
    calls = [ToolCall("x", call.name, json.dumps(call.arguments)) for call in case.expected_calls]
    calls[-1] = ToolCall("bad", "shipping", wrong)
    result = asyncio.run(evaluate(FixedBackend(Turn(calls=calls)), "model", case))
    assert not result.schema_pass
    assert not result.passed
    assert result.arguments_correct == 2


def test_duplicate_call_counts_as_error():
    case = cases()[0]
    calls = [
        ToolCall(str(i), call.name, json.dumps(call.arguments))
        for i, call in enumerate(case.expected_calls)
    ]
    calls.append(ToolCall("extra", calls[0].name, calls[0].arguments))
    result = asyncio.run(evaluate(FixedBackend(Turn(calls=calls[::-1])), "model", case))
    assert result.schema_pass
    assert not result.passed
    assert (result.arguments_correct, result.arguments_scored) == (3, 4)


def sse(arguments):
    fragments = [
        {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-42",
                                "type": "function",
                                "function": {"name": "region", "arguments": arguments[:6]},
                            }
                        ]
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": arguments[6:]},
                            }
                        ]
                    },
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {
            "choices": [],
            "usage": {"prompt_tokens": 125, "completion_tokens": 19, "total_tokens": 144},
        },
    ]
    return (
        "".join(
            "data: "
            + json.dumps(
                {
                    "id": "fixture",
                    "object": "chat.completion.chunk",
                    "created": 123,
                    "model": "fake",
                    **chunk,
                }
            )
            + "\n\n"
            for chunk in fragments
        )
        + "data: [DONE]\n\n"
    )


@pytest.mark.parametrize("retry_argument, expected", [("NORTH", True), ("north", False)])
def test_streamed_error_recovery(retry_argument, expected):
    requests = []

    def upstream(request):
        assert request.url == "https://api.x.ai/v1/chat/completions"
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["stream_options"] == {"include_usage": True}
        assert payload["parallel_tool_calls"] is False
        code = "north"
        if len(requests) == 2:
            assistant, tool = payload["messages"][-2:]
            assert assistant["tool_calls"][0]["function"]["arguments"] == '{"code": "north"}'
            assert tool["tool_call_id"] == "call-42"
            assert json.loads(tool["content"])["error"] == "InvalidParameterError"
            code = retry_argument
        return httpx.Response(
            200, text=sse(json.dumps({"code": code})), headers={"content-type": "text/event-stream"}
        )

    async def scenario():
        backend = XAIBackend(
            "test-token", httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        )
        try:
            case = next(case for case in cases() if case.id == "invalid-parameter")
            return await evaluate(backend, "fake", case)
        finally:
            await backend.close()

    outcome = asyncio.run(scenario())
    assert len(requests) == 2
    assert outcome.recovered is expected
    assert outcome.token_total("prompt_tokens") == 250
    assert outcome.token_total("completion_tokens") == 38
    assert 0 <= outcome.turns[0].ttft_ms <= outcome.turns[0].total_ms <= outcome.total_ms


def test_provider_errors_are_not_retried():
    calls = []

    def upstream(request):
        calls.append(request)
        return httpx.Response(429, json={"error": {"message": "Rate limited"}})

    async def scenario():
        backend = XAIBackend(
            "test-token", httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        )
        try:
            return await evaluate(backend, "fake", cases()[0])
        finally:
            await backend.close()

    outcome = asyncio.run(scenario())
    assert len(calls) == 1
    assert outcome.error == "http_429"
    assert outcome.token_total("prompt_tokens") is None
    assert not outcome.passed


def test_offline_cli_reports(tmp_path, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    execution = CliRunner().invoke(app, ["run", "--mock", "--output-dir", str(tmp_path)])
    assert execution.exit_code == 0, execution.output
    data = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "benchmark_report.md").read_text(encoding="utf-8")
    assert data["schema_version"] == 1
    assert data["mode"] == "mock"
    assert len(data["cases"]) == 18
    assert {row["suite"] for row in data["cases"]} == {suite.value for suite in Suite}
    assert all(row["passed"] and row["total_ms"] is None for row in data["cases"])
    assert "No model performance was measured." in markdown
    assert "| mock-a | All | 9/9 | 100.0% | 100.0% | 100.0% |" in markdown


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    execution = CliRunner().invoke(app, ["run", "--models", "grok-3"])
    assert execution.exit_code == 2
    assert "XAI_API_KEY" in execution.output
