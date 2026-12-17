"""Typer CLI for EvalGate evaluation runs, regression diffing, and CI quality gates."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from evalgate.core.config import load_dataset, load_experiment_config
from evalgate.core.diff import compute_regression_diff
from evalgate.core.gates import evaluate_quality_gate
from evalgate.core.models import EvalRun, GateThresholds, RegressionDiff
from evalgate.core.runner import AsyncEvalRunner
from evalgate.storage.db import create_engine_and_session, get_session, init_db
from evalgate.storage.repository import EvalRepository, load_run_json, save_run_json

app = typer.Typer(
    name="evalgate",
    help="Automated LLM & RAG Evaluation Framework with Regression Tracking and CI/CD Quality Gates.",
    no_args_is_help=True,
)
console = Console()


async def _persist_run(run: EvalRun) -> None:
    engine, session_factory = create_engine_and_session()
    try:
        await init_db(engine)
        async with get_session(session_factory) as session:
            repo = EvalRepository(session)
            await repo.save_run(run)
    finally:
        await engine.dispose()


def _render_run_summary(run: EvalRun) -> None:
    table = Table(title=f"EvalGate Run: {run.experiment_name} ({run.run_id})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")

    s = run.summary
    table.add_row("Model / Provider", f"{run.model} ({run.provider})")
    table.add_row("Dataset", f"{run.dataset_name} ({s.total_items} items)")
    table.add_row("Pass Rate", f"{s.pass_rate:.2%} ({s.passed_items}/{s.total_items})")
    table.add_row("Avg Score", f"{s.avg_score:.4f}")
    table.add_row("Avg / P95 Latency", f"{s.avg_latency_ms:.1f} ms / {s.p95_latency_ms:.1f} ms")
    table.add_row("Total Cost", f"${s.total_cost_usd:.6f}")
    for ev_name, ev_avg in s.evaluator_averages.items():
        table.add_row(f"  {ev_name}", f"{ev_avg:.4f}")

    console.print(table)


def _render_diff(diff: RegressionDiff) -> None:
    table = Table(title=f"Regression Diff: {diff.baseline_run_id} -> {diff.candidate_run_id}")
    table.add_column("Metric", style="cyan")
    table.add_column("Delta", style="yellow")

    table.add_row("Pass Rate Delta", f"{diff.pass_rate_delta:+.2%}")
    table.add_row("Avg Score Delta", f"{diff.avg_score_delta:+.4f}")
    table.add_row("Avg Latency Delta", f"{diff.avg_latency_delta_ms:+.1f} ms")
    table.add_row("Total Cost Delta", f"${diff.total_cost_delta_usd:+.6f}")
    table.add_row("Regressions (Pass -> Fail)", str(len(diff.regressions)))
    table.add_row("Improvements (Fail -> Pass)", str(len(diff.improvements)))
    table.add_row("Unchanged", str(diff.unchanged_count))
    console.print(table)

    if diff.regressions:
        reg_table = Table(title="Regressed Items")
        reg_table.add_column("Item ID", style="red")
        reg_table.add_column("Baseline Score")
        reg_table.add_column("Candidate Score")
        reg_table.add_column("Delta")
        for item in diff.regressions:
            reg_table.add_row(
                item.item_id,
                f"{item.baseline_score:.4f}",
                f"{item.candidate_score:.4f}",
                f"{item.score_delta:+.4f}",
            )
        console.print(reg_table)


@app.command("run")
def run_eval(
    dataset: Path = typer.Option(..., "--dataset", "-d", help="Path to golden dataset (.json or .csv)."),
    config: Path = typer.Option(..., "--config", "-c", help="Path to experiment config (.yaml or .json)."),
    baseline: Optional[Path] = typer.Option(None, "--baseline", "-b", help="Optional baseline run JSON for regression diff."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Optional output path to save run JSON."),
    min_pass_rate: float = typer.Option(0.85, "--min-pass-rate", help="Minimum pass rate gate (0.0 - 1.0)."),
    max_avg_latency_ms: Optional[float] = typer.Option(None, "--max-avg-latency-ms", help="Maximum average latency in ms."),
    max_total_cost_usd: Optional[float] = typer.Option(None, "--max-cost-usd", help="Maximum total run cost in USD."),
    max_regressions: Optional[int] = typer.Option(None, "--max-regressions", help="Maximum allowed pass-to-fail regressions."),
    save_db: bool = typer.Option(True, "--save-db/--no-save-db", help="Persist run to configured database."),
) -> None:
    """Execute an evaluation suite and enforce CI/CD quality gates."""
    exp_config = load_experiment_config(config)
    items = load_dataset(dataset)

    async def _execute() -> EvalRun:
        runner = AsyncEvalRunner(exp_config)
        run_obj = await runner.run(items, dataset_name=dataset.name)
        if save_db:
            await _persist_run(run_obj)
        return run_obj

    run_result = asyncio.run(_execute())
    _render_run_summary(run_result)

    if output:
        saved_path = save_run_json(run_result, output)
        console.print(f"[green]Saved run report to {saved_path}[/green]")

    diff_result: RegressionDiff | None = None
    if baseline is not None:
        baseline_run = load_run_json(baseline)
        diff_result = compute_regression_diff(baseline_run, run_result)
        _render_diff(diff_result)

    thresholds = GateThresholds(
        min_pass_rate=min_pass_rate,
        max_avg_latency_ms=max_avg_latency_ms,
        max_total_cost_usd=max_total_cost_usd,
        max_regressions=max_regressions if max_regressions is not None else (0 if diff_result is not None else None),
    )
    gate = evaluate_quality_gate(run_result, thresholds, diff=diff_result)

    if gate.passed:
        console.print("[bold green]QUALITY GATE PASSED[/bold green]")
        raise typer.Exit(code=0)

    console.print("[bold red]QUALITY GATE FAILED[/bold red]")
    for reason in gate.failure_reasons:
        console.print(f"  [red]- {reason}[/red]")
    raise typer.Exit(code=1)


@app.command("diff")
def diff_runs(
    baseline: Path = typer.Argument(..., help="Path to baseline run JSON."),
    candidate: Path = typer.Argument(..., help="Path to candidate run JSON."),
) -> None:
    """Compare two saved evaluation runs and display regressions."""
    base_run = load_run_json(baseline)
    cand_run = load_run_json(candidate)
    diff_result = compute_regression_diff(base_run, cand_run)
    _render_diff(diff_result)


@app.command("serve")
def serve_api(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", help="Bind port."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload."),
) -> None:
    """Start the EvalGate FastAPI server."""
    import uvicorn

    uvicorn.run("evalgate.api.main:app", host=host, port=port, reload=reload)
