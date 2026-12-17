"""Deterministic evaluators: exact match, regex, JSON schema, latency, and cost."""

from __future__ import annotations

import json
import re

import jsonschema

from evalgate.core.models import DatasetItem, EvaluatorScore, EvaluatorSpec, EvaluatorType, LLMResponse
from evalgate.evaluators.base import BaseEvaluator


class ExactMatchEvaluator(BaseEvaluator):
    """Compares model output against expected_output."""

    evaluator_type = EvaluatorType.EXACT_MATCH

    async def evaluate(
        self,
        item: DatasetItem,
        response: LLMResponse,
        spec: EvaluatorSpec,
    ) -> EvaluatorScore:
        if item.expected_output is None:
            return EvaluatorScore(
                evaluator=self.evaluator_type,
                score=1.0,
                passed=True,
                reason="No expected_output specified; skipped.",
            )

        case_sensitive = bool(spec.params.get("case_sensitive", False))
        strip_ws = bool(spec.params.get("strip", True))

        actual = response.output.strip() if strip_ws else response.output
        expected = item.expected_output.strip() if strip_ws else item.expected_output
        if not case_sensitive:
            actual = actual.lower()
            expected = expected.lower()

        matched = actual == expected
        score = 1.0 if matched else 0.0
        return EvaluatorScore(
            evaluator=self.evaluator_type,
            score=score,
            passed=score >= spec.threshold,
            reason="Exact match succeeded." if matched else f"Expected '{expected}', got '{actual}'.",
        )


class RegexMatchEvaluator(BaseEvaluator):
    """Checks whether model output matches a regular expression."""

    evaluator_type = EvaluatorType.REGEX_MATCH

    async def evaluate(
        self,
        item: DatasetItem,
        response: LLMResponse,
        spec: EvaluatorSpec,
    ) -> EvaluatorScore:
        pattern = spec.params.get("pattern") or item.regex_pattern
        if not pattern:
            return EvaluatorScore(
                evaluator=self.evaluator_type,
                score=1.0,
                passed=True,
                reason="No regex pattern specified; skipped.",
            )

        flags = re.IGNORECASE if spec.params.get("ignore_case", True) else 0
        matched = re.search(pattern, response.output, flags=flags) is not None
        score = 1.0 if matched else 0.0
        return EvaluatorScore(
            evaluator=self.evaluator_type,
            score=score,
            passed=score >= spec.threshold,
            reason=f"Matched pattern /{pattern}/." if matched else f"Output did not match /{pattern}/.",
        )


class JsonSchemaEvaluator(BaseEvaluator):
    """Validates that model output is JSON conforming to a JSON Schema."""

    evaluator_type = EvaluatorType.JSON_SCHEMA

    async def evaluate(
        self,
        item: DatasetItem,
        response: LLMResponse,
        spec: EvaluatorSpec,
    ) -> EvaluatorScore:
        schema = spec.params.get("schema") or item.json_schema
        raw_text = response.output.strip()

        # Strip optional markdown code fences
        if raw_text.startswith("```"):
            raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL).strip()

        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            return EvaluatorScore(
                evaluator=self.evaluator_type,
                score=0.0,
                passed=False,
                reason=f"Invalid JSON: {exc.msg}.",
            )

        if schema is None:
            return EvaluatorScore(
                evaluator=self.evaluator_type,
                score=1.0,
                passed=True,
                reason="Valid JSON (no schema constraint provided).",
            )

        try:
            jsonschema.validate(instance=parsed, schema=schema)
        except jsonschema.ValidationError as exc:
            return EvaluatorScore(
                evaluator=self.evaluator_type,
                score=0.0,
                passed=False,
                reason=f"JSON schema validation failed: {exc.message}.",
            )

        return EvaluatorScore(
            evaluator=self.evaluator_type,
            score=1.0,
            passed=True,
            reason="Valid JSON matching schema.",
        )


class LatencyEvaluator(BaseEvaluator):
    """Checks whether total response latency stays within max_ms."""

    evaluator_type = EvaluatorType.LATENCY

    async def evaluate(
        self,
        item: DatasetItem,
        response: LLMResponse,
        spec: EvaluatorSpec,
    ) -> EvaluatorScore:
        max_ms = float(spec.params.get("max_ms", 2500.0))
        actual = response.latency_ms
        passed = actual <= max_ms
        score = 1.0 if passed else max(0.0, round(max_ms / max(actual, 1.0), 4))
        return EvaluatorScore(
            evaluator=self.evaluator_type,
            score=score,
            passed=passed,
            reason=f"Latency {actual:.1f}ms <= {max_ms:.1f}ms." if passed else f"Latency {actual:.1f}ms exceeded {max_ms:.1f}ms.",
            details={"latency_ms": actual, "max_ms": max_ms},
        )


class CostEvaluator(BaseEvaluator):
    """Checks whether per-item token cost stays within max_usd."""

    evaluator_type = EvaluatorType.COST

    async def evaluate(
        self,
        item: DatasetItem,
        response: LLMResponse,
        spec: EvaluatorSpec,
    ) -> EvaluatorScore:
        max_usd = float(spec.params.get("max_usd", 0.05))
        actual = response.cost_usd
        passed = actual <= max_usd
        score = 1.0 if passed else max(0.0, round(max_usd / max(actual, 1e-9), 4))
        return EvaluatorScore(
            evaluator=self.evaluator_type,
            score=score,
            passed=passed,
            reason=f"Cost ${actual:.6f} <= ${max_usd:.6f}." if passed else f"Cost ${actual:.6f} exceeded ${max_usd:.6f}.",
            details={"cost_usd": actual, "max_usd": max_usd},
        )
