import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from .runner import Result


def percent(numerator: int, denominator: int) -> str:
    return f"{100 * numerator / denominator:.1f}%" if denominator else "n/a"


def average(values: list[float | None]) -> str:
    known = [value for value in values if value is not None]
    return f"{mean(known):.2f} ({len(known)}/{len(values)})" if known else "n/a"


HEADINGS = (
    "Model",
    "Suite",
    "Pass",
    "Schema",
    "Arguments",
    "Recovery",
    "TTFT ms",
    "Total ms",
    "Input tokens",
    "Output tokens",
    "Pass / 1k tokens",
    "API errors",
)


def comparison(results: list[Result]) -> list[list[str]]:
    groups: dict[tuple[str, str], list[Result]] = {}
    for result in results:
        groups.setdefault((result.model, "All"), []).append(result)
        groups.setdefault((result.model, result.suite), []).append(result)
    rows = []
    for (model, suite), group in groups.items():
        recovered = [result.recovered for result in group if result.recovered is not None]
        prompt = [result.token_total("prompt_tokens") for result in group]
        completion = [result.token_total("completion_tokens") for result in group]
        measured = [
            (result.passed, sent + received)
            for result, sent, received in zip(group, prompt, completion, strict=True)
            if sent is not None and received is not None
        ]
        measured_tokens = sum(count for _, count in measured)
        efficiency = (
            f"{1000 * sum(success for success, _ in measured) / measured_tokens:.3f}"
            f" ({len(measured)}/{len(group)})"
            if measured_tokens
            else "n/a"
        )
        rows.append(
            [
                model,
                suite,
                f"{sum(r.passed for r in group)}/{len(group)}",
                percent(sum(r.schema_pass for r in group), len(group)),
                percent(
                    sum(r.arguments_correct for r in group), sum(r.arguments_scored for r in group)
                ),
                percent(sum(recovered), len(recovered)),
                average([r.turns[0].ttft_ms if r.turns else None for r in group]),
                average([r.total_ms for r in group if not r.error]),
                average(prompt),
                average(completion),
                efficiency,
                str(sum(r.error is not None for r in group)),
            ]
        )
    return rows


def write_reports(output: Path, results: list[Result], *, mock: bool) -> None:
    output.mkdir(parents=True, exist_ok=True)
    mode = "mock" if mock else "live"
    rows = comparison(results)
    document = {
        "schema_version": 1,
        "mode": mode,
        "headings": HEADINGS,
        "comparison": rows,
        "cases": [asdict(result) for result in results],
    }
    (output / "results.json").write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Grok Tool Bench",
        "",
        "**Mode: mock.** Deterministic fixture responses. No model performance was measured."
        if mock
        else "**Mode: live.** Results from xAI Chat Completions.",
        "",
        "Latency and usage means show the coverage as measured cases / relevant cases. "
        "TTFT is measured on the first assistant turn. Total latency covers the whole case. "
        "API failures are counted separately and excluded from the total-latency mean.",
        "",
        "| " + " | ".join(HEADINGS) + " |",
        "| " + " | ".join("---" for _ in HEADINGS) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
        "See `results.json` for per-case outcomes, turn timing, and usage.",
        "",
    ]
    (output / "benchmark_report.md").write_text("\n".join(lines), encoding="utf-8")
