"""Core Pydantic v2 data models for EvalGate."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class ProviderName(str, Enum):
    """Supported LLM provider adapters."""

    OPENAI = "openai"
    GEMINI = "gemini"
    ANTHROPIC = "anthropic"
    MOCK = "mock"


class EvaluatorType(str, Enum):
    """Available evaluator types."""

    EXACT_MATCH = "exact_match"
    REGEX_MATCH = "regex_match"
    JSON_SCHEMA = "json_schema"
    LATENCY = "latency"
    COST = "cost"
    FAITHFULNESS = "faithfulness"
    ANSWER_RELEVANCE = "answer_relevance"
    HALLUCINATION = "hallucination"
    TOOL_CALL_ACCURACY = "tool_call_accuracy"


class DatasetItem(BaseModel):
    """Single golden dataset test case."""

    id: str
    input: str
    context: list[str] = Field(default_factory=list)
    expected_output: str | None = None
    expected_tool_calls: list[dict[str, Any]] | None = None
    json_schema: dict[str, Any] | None = None
    regex_pattern: str | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluatorSpec(BaseModel):
    """Configuration for a single evaluator in an experiment."""

    type: EvaluatorType
    threshold: float = 0.7
    weight: float = 1.0
    params: dict[str, Any] = Field(default_factory=dict)


class JudgeConfig(BaseModel):
    """LLM-as-a-Judge configuration."""

    provider: ProviderName = ProviderName.OPENAI
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 512


class ModelConfig(BaseModel):
    """Target model & prompt configuration under evaluation."""

    provider: ProviderName = ProviderName.OPENAI
    model: str = "gpt-4o-mini"
    system_prompt: str = "You are a helpful, accurate assistant. Answer using only the provided context."
    user_prompt_template: str = "{input}"
    temperature: float = 0.0
    max_tokens: int = 1024
    extra_params: dict[str, Any] = Field(default_factory=dict)


class ExperimentConfig(BaseModel):
    """Full experiment configuration loaded from YAML."""

    name: str
    version: str = "v1"
    description: str = ""
    target: ModelConfig = Field(default_factory=ModelConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    evaluators: list[EvaluatorSpec] = Field(
        default_factory=lambda: [
            EvaluatorSpec(type=EvaluatorType.FAITHFULNESS, threshold=0.7),
            EvaluatorSpec(type=EvaluatorType.ANSWER_RELEVANCE, threshold=0.7),
        ]
    )
    concurrency: int = Field(default=5, ge=1, le=100)
    max_retries: int = Field(default=3, ge=0, le=10)
    timeout_s: float = Field(default=30.0, gt=0)


class EvaluatorScore(BaseModel):
    """Result from a single evaluator on a single dataset item."""

    evaluator: EvaluatorType
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    """Normalized response returned by any LLM provider adapter."""

    output: str
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    ttft_ms: float = 0.0
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    raw: dict[str, Any] = Field(default_factory=dict)


class ItemResult(BaseModel):
    """Evaluation result for a single dataset item."""

    item_id: str
    input: str
    output: str
    expected_output: str | None = None
    context: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    passed: bool
    overall_score: float = Field(ge=0.0, le=1.0)
    scores: list[EvaluatorScore] = Field(default_factory=list)
    ttft_ms: float = 0.0
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None


class RunSummary(BaseModel):
    """Aggregate metrics across all items in an evaluation run."""

    total_items: int
    passed_items: int
    failed_items: int
    error_items: int = 0
    pass_rate: float = Field(ge=0.0, le=1.0)
    avg_score: float = Field(ge=0.0, le=1.0)
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    avg_ttft_ms: float = 0.0
    total_cost_usd: float = 0.0
    evaluator_averages: dict[str, float] = Field(default_factory=dict)


class EvalRun(BaseModel):
    """Complete evaluation run record."""

    run_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    experiment_name: str
    experiment_version: str = "v1"
    dataset_name: str
    model: str
    provider: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    summary: RunSummary
    results: list[ItemResult] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)


class RegressionItem(BaseModel):
    """Per-item comparison between baseline and candidate runs."""

    item_id: str
    status: str  # "regressed", "improved", "unchanged_pass", "unchanged_fail"
    baseline_passed: bool
    candidate_passed: bool
    baseline_score: float
    candidate_score: float
    score_delta: float


class RegressionDiff(BaseModel):
    """Run-to-run regression diff report."""

    baseline_run_id: str
    candidate_run_id: str
    pass_rate_delta: float
    avg_score_delta: float
    avg_latency_delta_ms: float
    total_cost_delta_usd: float
    regressions: list[RegressionItem] = Field(default_factory=list)
    improvements: list[RegressionItem] = Field(default_factory=list)
    unchanged_count: int = 0


class GateThresholds(BaseModel):
    """CI/CD quality gate thresholds."""

    min_pass_rate: float = 0.85
    max_avg_latency_ms: float | None = None
    max_total_cost_usd: float | None = None
    max_regressions: int | None = 0


class GateResult(BaseModel):
    """Outcome of evaluating quality gates."""

    passed: bool
    checks: list[dict[str, Any]] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
