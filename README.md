# Grok Tool Bench

Grok Tool Bench is a Python CLI for reproducible evaluations of Grok function calling and structured outputs. It sends the same synthetic fixtures to each model and scores the results locally. The offline runner exercises the scoring and reporting pipeline with deterministic example responses.

## Install

Requires Python 3.11 or newer. From the repository root, install into a virtual environment using pip or run the CLI directly with uv.

```sh
python -m pip install -e ".[dev]"
grok-tool-bench run --mock --output-dir runs/mock
uv run grok-tool-bench run --mock --output-dir runs/mock
```

The mock run needs no key and makes no network calls after installation. Set `XAI_API_KEY` in the shell for live runs. The example below uses the model IDs from the original benchmark brief. Choose IDs available in your [xAI console](https://console.x.ai/team/default/models) with support for Chat Completions, tools, JSON-schema outputs, and the long-context fixture.

```sh
grok-tool-bench run --models grok-3,grok-3-mini --output-dir runs/live
grok-tool-bench run --models grok-4.7 --suite parallel_orchestration --output-dir runs/tools
```

Live requests may consume API credits. Model and case requests run sequentially to reduce client-side contention. The runner disables HTTP retries and retains per-case provider errors. It writes both reports before returning exit code 1 when any API request fails. Scoring failures are recorded as benchmark outcomes.

## Suites

| Suite | Fixture | Scoring |
| --- | --- | --- |
| `parallel_orchestration` | Checkout workflows ask for three, four, or five calls in one assistant turn against synthetic tool definitions. | Call count, tool names, and strict argument matches. Order is irrelevant. |
| `deep_schema_adherence` | Two shipment records with five nested object levels, enumerated values, required nullable fields, and bounded arrays. | Validate JSON with Pydantic, reject duplicate keys, and compare field values to the fixture. |
| `tool_error_recovery` | An in-process tool returns a simulated rate limit, an invalid parameter, or a missing record with a replacement ID. | Validate the first call, send the error in the tool transcript, and score the next call. A rate limit can require an identical retry. |
| `long_context_needle_tools` | One routing instruction sits near the middle of a synthetic warehouse log of more than 70,000 whitespace-delimited words. Related tools act as distractors. | Require the exact tool name and arguments. The API token count is reported when available. |

## Reports

The runner writes `benchmark_report.md` for GitHub issues and pull requests and `results.json` for analysis. Reports contain model- and suite-level comparisons. JSON keeps individual checks, streamed assistant output, finish reasons, usage, and injected error codes. Use a distinct output directory per run to preserve previous results.

Example from the offline fixtures:

| Model | Suite | Cases passed | Schema | Arguments | Recovery | TTFT |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| mock-a | All | 9/9 | 100.0% | 100.0% | 100.0% | n/a |
| mock-a | tool_error_recovery | 3/3 | 100.0% | 100.0% | 100.0% | n/a |

- **TTFT** is elapsed time to the first visible text or streamed tool name or argument fragment in the first assistant turn. Role and reasoning metadata are excluded. Per-turn TTFT is available in JSON.
- **Total latency** spans the whole case, including the recovery round trip where applicable. Case timing includes local overhead. Transport failures are excluded from the aggregate total-latency mean.
- **Schema pass rate** is the share of cases with schema-valid output for the scored turn. A call with the wrong value can still be schema valid. Missing responses and API errors count as failed checks.
- **Argument accuracy** is exact-match accuracy at the whole-call level. Extra or repeated calls increase the denominator. For structured output the entire record is one exact-match item.
- **Self-correction rate** is the fraction of recovery fixtures where both the required initial call and the corrected retry pass. The denominator includes cases that never reach the retry.
- **Token efficiency** is cases passed per 1,000 provider-reported prompt plus completion tokens among cases with complete usage data. Each case counts all of its turns. Missing timing and usage, including offline runs, are shown as `n/a`. Live aggregate values include sample coverage.

## Contributing evaluation tasks

1. Define a deterministic `Case` in `src/grok_tool_bench/cases.py`. Give it a unique ID and specify its prompt, tool schemas, and exact expected output or calls.
2. Add the case to `cases()`. For recovery, supply the required first call and fixture error as well as the expected retry. Keep data synthetic and avoid dependencies on external services.
3. Add a scoring test for the failure mode your fixture targets and rerun the offline CLI.

```sh
ruff check .
ruff format --check .
pytest
grok-tool-bench run --mock --output-dir runs/mock
```

MIT licensed. See [LICENSE](LICENSE).
