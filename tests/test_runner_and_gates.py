"""Integration tests for AsyncEvalRunner, regression diffing, gates, and dataset loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from evalgate.core.config import load_dataset
from evalgate.core.diff import compute_regression_diff
from evalgate.core.gates import evaluate_quality_gate
from evalgate.core.models import (
    DatasetItem,
    EvalRun,
    EvaluatorSpec,
    EvaluatorType,
    ExperimentConfig,
    GateThresholds,
    ItemResult,
    ModelConfig,
    ProviderName,
    RunSummary,
)
from evalgate.core.runner import AsyncEvalRunner
from evalgate.providers.mock_provider import MockProvider


@pytest.mark.asyncio
async def test_async_eval_runner_executes_concurrently() -> None:
    config = ExperimentConfig(
        name="test-exp",
        version="v1",
        target=ModelConfig(provider=ProviderName.MOCK, model="mock-model"),
        evaluators=[
            EvaluatorSpec(type=EvaluatorType.FAITHFULNESS, threshold=0.7),
            EvaluatorSpec(type=EvaluatorType.LATENCY, threshold=1.0, params={"max_ms": 1000}),
        ],
        concurrency=3,
    )
    items = [
        DatasetItem(
            id=f"item-{i}",
            input=f"Question {i}?",
            context=[f"Answer {i} is grounded in context."],
        )
        for i in range(5)
    ]

    runner = AsyncEvalRunner(config, target_provider=MockProvider(), judge_provider=MockProvider())
    run = await runner.run(items, dataset_name="test-ds")

    assert run.summary.total_items == 5
    assert run.summary.passed_items == 5
    assert run.summary.pass_rate == 1.0
    assert len(run.results) == 5


def test_regression_diff_and_quality_gate() -> None:
    baseline = EvalRun(
        run_id="base-1",
        experiment_name="exp",
        dataset_name="ds",
        model="gpt-4o-mini",
        provider="openai",
        summary=RunSummary(
            total_items=2,
            passed_items=2,
            failed_items=0,
            pass_rate=1.0,
            avg_score=0.95,
            avg_latency_ms=200.0,
            total_cost_usd=0.002,
        ),
        results=[
            ItemResult(item_id="a", input="q1", output="o1", passed=True, overall_score=0.95),
            ItemResult(item_id="b", input="q2", output="o2", passed=True, overall_score=0.95),
        ],
    )
    candidate = EvalRun(
        run_id="cand-1",
        experiment_name="exp",
        dataset_name="ds",
        model="gemini-2.5-flash",
        provider="gemini",
        summary=RunSummary(
            total_items=2,
            passed_items=1,
            failed_items=1,
            pass_rate=0.5,
            avg_score=0.65,
            avg_latency_ms=300.0,
            total_cost_usd=0.001,
        ),
        results=[
            ItemResult(item_id="a", input="q1", output="o1", passed=True, overall_score=0.95),
            ItemResult(item_id="b", input="q2", output="wrong", passed=False, overall_score=0.35),
        ],
    )

    diff = compute_regression_diff(baseline, candidate)
    assert len(diff.regressions) == 1
    assert diff.regressions[0].item_id == "b"
    assert diff.pass_rate_delta == -0.5

    gate = evaluate_quality_gate(
        candidate,
        GateThresholds(min_pass_rate=0.85, max_regressions=0),
        diff=diff,
    )
    assert gate.passed is False
    assert len(gate.failure_reasons) == 2


def test_load_csv_dataset(tmp_path: Path) -> None:
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        'id,input,context,expected_output,tags\n'
        'row-1,"What is SLA?","[""99.9% uptime""]","99.9% uptime","sla;prod"\n',
        encoding="utf-8",
    )
    items = load_dataset(csv_file)
    assert len(items) == 1
    assert items[0].id == "row-1"
    assert items[0].context == ["99.9% uptime"]
    assert items[0].tags == ["sla", "prod"]
