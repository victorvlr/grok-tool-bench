import json
from dataclasses import dataclass, field
from time import perf_counter
from typing import Protocol

from openai import APIConnectionError, APIError, APIStatusError
from pydantic import ValidationError

from .backend import ToolCall, Turn
from .cases import Call, Case, StructuredOrder, Suite


class Backend(Protocol):
    async def complete(self, model: str, case: Case, messages: list[dict]) -> Turn: ...


@dataclass
class Result:
    model: str
    suite: str
    case_id: str
    context_words: int | None
    schema_pass: bool = False
    arguments_correct: int = 0
    arguments_scored: int = 1
    recovered: bool | None = None
    passed: bool = False
    turns: list[Turn] = field(default_factory=list)
    fixture_error: str | None = None
    error: str | None = None
    total_ms: float | None = None

    def token_total(self, field_name: str) -> int | None:
        counts = [getattr(turn, field_name) for turn in self.turns]
        if self.turns and self.error is None and all(count is not None for count in counts):
            return sum(counts)
        return None


def unique_keys(items: list[tuple]) -> dict:
    output = {}
    for key, value in items:
        if key in output:
            raise ValueError("Duplicate JSON member")
        output[key] = value
    return output


def decode_calls(case: Case, calls: list[ToolCall]) -> list[Call | None]:
    types = {"string": str, "integer": int}
    tools = {tool.name: tool.parameters for tool in case.tools}
    decoded = []
    for call in calls:
        parameters = tools.get(call.name)
        try:
            arguments = json.loads(call.arguments, object_pairs_hook=unique_keys)
        except ValueError:
            arguments = None
        if (
            parameters is not None
            and isinstance(arguments, dict)
            and arguments.keys() == parameters.keys()
            and all(type(arguments[key]) is types[kind] for key, kind in parameters.items())
        ):
            decoded.append(Call(call.name, arguments))
        else:
            decoded.append(None)
    return decoded


def score_calls(case: Case, calls: list[ToolCall], result: Result) -> None:
    decoded = decode_calls(case, calls)
    result.schema_pass = bool(decoded) and None not in decoded
    remaining = list(case.expected_calls)
    for call in decoded:
        if call in remaining:
            remaining.remove(call)
    result.arguments_correct = len(case.expected_calls) - len(remaining)
    result.arguments_scored = max(len(case.expected_calls), len(calls))
    result.passed = result.schema_pass and result.arguments_correct == result.arguments_scored


def score_structured(case: Case, turn: Turn, result: Result) -> None:
    try:
        json.loads(turn.text, object_pairs_hook=unique_keys)
        output = StructuredOrder.model_validate_json(turn.text)
    except (ValueError, ValidationError):
        return
    result.schema_pass = not turn.calls
    result.passed = result.schema_pass and output.model_dump(mode="json") == case.expected_output
    result.arguments_correct = int(result.passed)


async def evaluate(backend: Backend, model: str, case: Case, *, mock: bool = False) -> Result:
    result = Result(
        model,
        case.suite.value,
        case.id,
        case.context_words,
        arguments_scored=max(1, len(case.expected_calls)),
        recovered=False if case.recovery else None,
    )
    messages = [{"role": "user", "content": case.prompt}]
    start = perf_counter()
    try:
        turn = await backend.complete(model, case, messages)
        result.turns.append(turn)
        if case.recovery:
            initial = decode_calls(case, turn.calls)
            if initial != [case.recovery.first_call] or not turn.calls[0].id:
                result.schema_pass = bool(initial) and None not in initial
                return result
            call = turn.calls[0]
            result.fixture_error = case.recovery.code
            messages = [
                *messages,
                {"role": "assistant", "content": turn.text or None, "tool_calls": [call.wire()]},
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(
                        {
                            "error": case.recovery.code,
                            "message": case.recovery.message,
                        }
                    ),
                },
            ]
            turn = await backend.complete(model, case, messages)
            result.turns.append(turn)
        if case.suite is Suite.schema:
            score_structured(case, turn, result)
        else:
            score_calls(case, turn.calls, result)
        if case.recovery:
            result.recovered = result.passed
    except APIStatusError as exc:
        result.error = f"http_{exc.status_code}"
    except APIConnectionError as exc:
        result.error = type(exc).__name__
    except APIError as exc:
        result.error = type(exc).__name__
    finally:
        if not mock:
            result.total_ms = (perf_counter() - start) * 1000
    return result
