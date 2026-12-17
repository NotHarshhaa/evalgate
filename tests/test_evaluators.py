"""Unit tests for deterministic and LLM-as-a-Judge evaluators."""

from __future__ import annotations

import pytest

from evalgate.core.models import DatasetItem, EvaluatorSpec, EvaluatorType, LLMResponse
from evalgate.evaluators.deterministic import (
    CostEvaluator,
    ExactMatchEvaluator,
    JsonSchemaEvaluator,
    LatencyEvaluator,
    RegexMatchEvaluator,
)
from evalgate.evaluators.llm_judge import LLMJudgeEvaluator
from evalgate.providers.mock_provider import MockProvider


@pytest.mark.asyncio
async def test_exact_match_evaluator() -> None:
    item = DatasetItem(id="1", input="q", expected_output="72 hours")
    spec = EvaluatorSpec(type=EvaluatorType.EXACT_MATCH, threshold=1.0)
    ev = ExactMatchEvaluator()

    pass_res = await ev.evaluate(item, LLMResponse(output="  72 Hours "), spec)
    assert pass_res.passed is True
    assert pass_res.score == 1.0

    fail_res = await ev.evaluate(item, LLMResponse(output="24 hours"), spec)
    assert fail_res.passed is False
    assert fail_res.score == 0.0


@pytest.mark.asyncio
async def test_regex_match_evaluator() -> None:
    item = DatasetItem(id="2", input="q", regex_pattern=r"\b72\s+hours\b")
    spec = EvaluatorSpec(type=EvaluatorType.REGEX_MATCH, threshold=1.0)
    ev = RegexMatchEvaluator()

    res = await ev.evaluate(item, LLMResponse(output="Retried for up to 72 hours."), spec)
    assert res.passed is True

    fail_res = await ev.evaluate(item, LLMResponse(output="Retried for 10 minutes."), spec)
    assert fail_res.passed is False


@pytest.mark.asyncio
async def test_json_schema_evaluator() -> None:
    schema = {
        "type": "object",
        "required": ["status", "hours"],
        "properties": {"status": {"type": "string"}, "hours": {"type": "integer"}},
    }
    item = DatasetItem(id="3", input="q", json_schema=schema)
    spec = EvaluatorSpec(type=EvaluatorType.JSON_SCHEMA, threshold=1.0)
    ev = JsonSchemaEvaluator()

    valid = await ev.evaluate(item, LLMResponse(output='```json\n{"status": "ok", "hours": 72}\n```'), spec)
    assert valid.passed is True

    invalid = await ev.evaluate(item, LLMResponse(output='{"status": "ok"}'), spec)
    assert invalid.passed is False


@pytest.mark.asyncio
async def test_latency_and_cost_evaluators() -> None:
    item = DatasetItem(id="4", input="q")
    lat_ev = LatencyEvaluator()
    cost_ev = CostEvaluator()

    lat_pass = await lat_ev.evaluate(
        item,
        LLMResponse(output="ok", latency_ms=500.0),
        EvaluatorSpec(type=EvaluatorType.LATENCY, params={"max_ms": 1000}),
    )
    assert lat_pass.passed is True

    lat_fail = await lat_ev.evaluate(
        item,
        LLMResponse(output="ok", latency_ms=1500.0),
        EvaluatorSpec(type=EvaluatorType.LATENCY, params={"max_ms": 1000}),
    )
    assert lat_fail.passed is False

    cost_pass = await cost_ev.evaluate(
        item,
        LLMResponse(output="ok", cost_usd=0.001),
        EvaluatorSpec(type=EvaluatorType.COST, params={"max_usd": 0.01}),
    )
    assert cost_pass.passed is True


@pytest.mark.asyncio
async def test_llm_judge_evaluator_with_mock() -> None:
    item = DatasetItem(
        id="5",
        input="What is the retry window?",
        context=["Failed webhook deliveries are retried for up to 72 hours."],
    )
    response = LLMResponse(output="Failed webhook deliveries are retried for up to 72 hours.")
    judge = LLMJudgeEvaluator(EvaluatorType.FAITHFULNESS, MockProvider())

    score = await judge.evaluate(
        item,
        response,
        EvaluatorSpec(type=EvaluatorType.FAITHFULNESS, threshold=0.7),
    )
    assert score.passed is True
    assert score.score >= 0.7
    assert score.reason != ""
