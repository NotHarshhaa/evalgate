"""High-throughput async evaluation runner with concurrency semaphores and retries."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable
from typing import TypeVar

from evalgate.core.models import (
    DatasetItem,
    EvalRun,
    EvaluatorScore,
    ExperimentConfig,
    ItemResult,
    LLMResponse,
    RunSummary,
)
from evalgate.evaluators.registry import build_evaluator
from evalgate.providers.base import BaseLLMProvider, get_provider

T = TypeVar("T")


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay_s: float = 0.5,
) -> T:
    """Execute an async callable with exponential backoff retries."""
    attempt = 0
    while True:
        try:
            return await fn()
        except Exception:
            if attempt >= max_retries:
                raise
            delay = base_delay_s * (2**attempt)
            attempt += 1
            await asyncio.sleep(delay)


def format_user_prompt(template: str, item: DatasetItem) -> str:
    """Render user_prompt_template with item input and context."""
    context_text = "\n".join(f"- {c}" for c in item.context) if item.context else ""
    if "{context}" in template:
        return template.format(input=item.input, context=context_text)
    if context_text:
        return f"Context:\n{context_text}\n\nQuestion: {template.format(input=item.input)}"
    return template.format(input=item.input)


def compute_summary(results: list[ItemResult]) -> RunSummary:
    """Aggregate per-item evaluation results into a RunSummary."""
    total = len(results)
    if total == 0:
        return RunSummary(
            total_items=0,
            passed_items=0,
            failed_items=0,
            error_items=0,
            pass_rate=0.0,
            avg_score=0.0,
        )

    passed_items = sum(1 for r in results if r.passed)
    error_items = sum(1 for r in results if r.error is not None)
    failed_items = total - passed_items

    latencies = sorted(r.latency_ms for r in results)
    p95_idx = min(total - 1, max(0, math.ceil(0.95 * total) - 1))

    eval_totals: dict[str, list[float]] = {}
    for res in results:
        for sc in res.scores:
            eval_totals.setdefault(sc.evaluator.value, []).append(sc.score)

    evaluator_averages = {
        name: round(sum(vals) / len(vals), 4) for name, vals in eval_totals.items()
    }

    return RunSummary(
        total_items=total,
        passed_items=passed_items,
        failed_items=failed_items,
        error_items=error_items,
        pass_rate=round(passed_items / total, 4),
        avg_score=round(sum(r.overall_score for r in results) / total, 4),
        avg_latency_ms=round(sum(r.latency_ms for r in results) / total, 2),
        p95_latency_ms=round(latencies[p95_idx], 2),
        avg_ttft_ms=round(sum(r.ttft_ms for r in results) / total, 2),
        total_cost_usd=round(sum(r.cost_usd for r in results), 8),
        evaluator_averages=evaluator_averages,
    )


class AsyncEvalRunner:
    """Runs golden dataset evaluations concurrently against a target LLM and evaluators."""

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        target_provider: BaseLLMProvider | None = None,
        judge_provider: BaseLLMProvider | None = None,
    ) -> None:
        self.config = config
        self.target_provider = target_provider or get_provider(
            config.target.provider,
            config.target.model,
            timeout_s=config.timeout_s,
        )
        self.judge_provider = judge_provider or get_provider(
            config.judge.provider,
            config.judge.model,
            timeout_s=config.timeout_s,
        )

    async def run(self, dataset: list[DatasetItem], dataset_name: str = "dataset") -> EvalRun:
        """Evaluate every item in the dataset with bounded concurrency."""
        semaphore = asyncio.Semaphore(self.config.concurrency)
        evaluators = [
            (spec, build_evaluator(spec.type, judge_provider=self.judge_provider))
            for spec in self.config.evaluators
        ]

        async def _eval_one(item: DatasetItem) -> ItemResult:
            async with semaphore:
                return await self._evaluate_item(item, evaluators)

        results = await asyncio.gather(*(_eval_one(item) for item in dataset))
        summary = compute_summary(list(results))

        return EvalRun(
            experiment_name=self.config.name,
            experiment_version=self.config.version,
            dataset_name=dataset_name,
            model=self.config.target.model,
            provider=self.config.target.provider.value,
            summary=summary,
            results=list(results),
            config=self.config.model_dump(mode="json"),
        )

    async def _evaluate_item(self, item: DatasetItem, evaluators: list[tuple]) -> ItemResult:
        user_prompt = format_user_prompt(self.config.target.user_prompt_template, item)

        try:
            response: LLMResponse = await retry_async(
                lambda: self.target_provider.generate(
                    system_prompt=self.config.target.system_prompt,
                    user_prompt=user_prompt,
                    temperature=self.config.target.temperature,
                    max_tokens=self.config.target.max_tokens,
                    extra_params=self.config.target.extra_params or None,
                ),
                max_retries=self.config.max_retries,
            )
        except Exception as exc:
            return ItemResult(
                item_id=item.id,
                input=item.input,
                output="",
                expected_output=item.expected_output,
                context=item.context,
                tags=item.tags,
                passed=False,
                overall_score=0.0,
                error=f"Target generation failed: {exc}",
            )

        async def _run_evaluator(spec, evaluator) -> EvaluatorScore:
            try:
                return await retry_async(
                    lambda: evaluator.evaluate(item, response, spec),
                    max_retries=self.config.max_retries,
                )
            except Exception as exc:
                return EvaluatorScore(
                    evaluator=spec.type,
                    score=0.0,
                    passed=False,
                    reason=f"Evaluator error: {exc}",
                )

        scores = list(await asyncio.gather(*(_run_evaluator(spec, ev) for spec, ev in evaluators)))

        if scores:
            total_weight = sum(spec.weight for spec, _ in evaluators) or 1.0
            weighted_sum = sum(sc.score * spec.weight for (spec, _), sc in zip(evaluators, scores))
            overall_score = round(weighted_sum / total_weight, 4)
            passed = all(sc.passed for sc in scores)
        else:
            overall_score = 1.0
            passed = True

        return ItemResult(
            item_id=item.id,
            input=item.input,
            output=response.output,
            expected_output=item.expected_output,
            context=item.context,
            tags=item.tags,
            passed=passed,
            overall_score=overall_score,
            scores=scores,
            ttft_ms=response.ttft_ms,
            latency_ms=response.latency_ms,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=response.cost_usd,
        )
