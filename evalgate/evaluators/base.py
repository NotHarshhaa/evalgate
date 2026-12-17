"""Base evaluator interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from evalgate.core.models import DatasetItem, EvaluatorScore, EvaluatorSpec, EvaluatorType, LLMResponse


class BaseEvaluator(ABC):
    """Abstract base class for deterministic and LLM-judge evaluators."""

    evaluator_type: EvaluatorType

    @abstractmethod
    async def evaluate(
        self,
        item: DatasetItem,
        response: LLMResponse,
        spec: EvaluatorSpec,
    ) -> EvaluatorScore:
        """Score a model response for a dataset item."""
