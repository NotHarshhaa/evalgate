"""Registry resolving EvaluatorType to concrete evaluator instances."""

from __future__ import annotations

from evalgate.core.models import EvaluatorType
from evalgate.evaluators.base import BaseEvaluator
from evalgate.evaluators.deterministic import (
    CostEvaluator,
    ExactMatchEvaluator,
    JsonSchemaEvaluator,
    LatencyEvaluator,
    RegexMatchEvaluator,
)
from evalgate.evaluators.llm_judge import LLMJudgeEvaluator, RUBRIC_DESCRIPTIONS
from evalgate.providers.base import BaseLLMProvider

_DETERMINISTIC_MAP: dict[EvaluatorType, type[BaseEvaluator]] = {
    EvaluatorType.EXACT_MATCH: ExactMatchEvaluator,
    EvaluatorType.REGEX_MATCH: RegexMatchEvaluator,
    EvaluatorType.JSON_SCHEMA: JsonSchemaEvaluator,
    EvaluatorType.LATENCY: LatencyEvaluator,
    EvaluatorType.COST: CostEvaluator,
}


def build_evaluator(
    evaluator_type: EvaluatorType,
    judge_provider: BaseLLMProvider | None = None,
) -> BaseEvaluator:
    """Instantiate an evaluator by type."""
    if evaluator_type in _DETERMINISTIC_MAP:
        return _DETERMINISTIC_MAP[evaluator_type]()

    if evaluator_type in RUBRIC_DESCRIPTIONS:
        if judge_provider is None:
            raise ValueError(f"Evaluator '{evaluator_type.value}' requires a judge_provider.")
        return LLMJudgeEvaluator(evaluator_type=evaluator_type, judge_provider=judge_provider)

    raise ValueError(f"Unknown evaluator type: {evaluator_type}")
