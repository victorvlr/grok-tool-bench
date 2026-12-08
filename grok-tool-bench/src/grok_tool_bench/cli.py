import asyncio
import os
import re
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from .backend import MockBackend, XAIBackend
from .cases import Suite, cases
from .report import HEADINGS, comparison, write_reports
from .runner import Result, evaluate

app = typer.Typer(help="Benchmark Grok tool calling and structured outputs.", no_args_is_help=True)
console = Console()


@app.callback()
def main() -> None:
    """Evaluate predefined tasks and export reproducible comparisons."""


async def run_cases(models: list[str], suites: list[Suite], key: str | None) -> list[Result]:
    selected = [case for case in cases() if not suites or case.suite in suites]
    backend = XAIBackend(key) if key else MockBackend()
    results = []
    try:
        with Progress(console=console, transient=True) as progress:
            task = progress.add_task("Running benchmark", total=len(models) * len(selected))
            for model in models:
                for case in selected:
                    results.append(await evaluate(backend, model, case, mock=key is None))
                    progress.advance(task)
    finally:
        if isinstance(backend, XAIBackend):
            await backend.close()
    return results


@app.command()
def run(
    mock: Annotated[bool, typer.Option(help="Use deterministic offline responses.")] = False,
    models: Annotated[str | None, typer.Option(help="Comma-separated model IDs.")] = None,
    suite: Annotated[list[Suite] | None, typer.Option(help="Select suites. Repeatable.")] = None,
    output_dir: Annotated[
        Path, typer.Option(help="Directory for JSON and Markdown exports.")
    ] = Path("."),
) -> None:
    """Run selected suites against one or more models."""
    if models is None:
        if not mock:
            raise typer.BadParameter(
                "Supply model IDs from your xAI console.", param_hint="--models"
            )
        models = "mock-a,mock-b"
    names = list(dict.fromkeys(part.strip() for part in models.split(",")))
    if any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}", name) for name in names):
        raise typer.BadParameter("Expected comma-separated model IDs.", param_hint="--models")

    key = None if mock else os.environ.get("XAI_API_KEY", "").strip()
    if not mock and not key:
        typer.echo("Set XAI_API_KEY in your environment or run with --mock.", err=True)
        raise typer.Exit(2)

    results = asyncio.run(run_cases(names, suite or [], key))
    try:
        write_reports(output_dir, results, mock=mock)
    except OSError as exc:
        typer.echo(f"Could not write reports: {exc}", err=True)
        raise typer.Exit(2) from exc

    table = Table(title="Offline mock benchmark" if mock else "Live benchmark")
    for heading in (*HEADINGS[:4], "Args", "Retry", "TTFT", "Total"):
        table.add_column(heading, overflow="fold")
    for row in comparison(results):
        table.add_row(*row[:8])
    console.print(table)
    typer.echo(f"Saved benchmark_report.md and results.json to {output_dir}")
    if any(result.error for result in results):
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
