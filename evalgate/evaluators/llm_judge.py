"""LLM-as-a-Judge evaluators with Pydantic-enforced structured grading."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field

from evalgate.core.models import DatasetItem, EvaluatorScore, EvaluatorSpec, EvaluatorType, LLMResponse
from evalgate.evaluators.base import BaseEvaluator
from evalgate.providers.base import BaseLLMProvider


class JudgeVerdict(BaseModel):
    """Structured rubric verdict returned by the judge LLM."""

    score: float = Field(ge=0.0, le=1.0)
    reason: str


RUBRIC_DESCRIPTIONS: dict[EvaluatorType, str] = {
    EvaluatorType.FAITHFULNESS: (
        "Evaluate Faithfulness: Is every factual claim in the Answer fully supported by the provided Context? "
        "1.0 = completely grounded in Context, 0.0 = contradicts or fabricates facts not in Context."
    ),
    EvaluatorType.ANSWER_RELEVANCE: (
        "Evaluate Answer Relevance: Does the Answer directly, completely, and concisely address the Question? "
        "1.0 = directly and thoroughly answers the Question, 0.0 = off-topic or unhelpful."
    ),
    EvaluatorType.HALLUCINATION: (
        "Evaluate Non-Hallucination: Score 1.0 if the Answer contains NO unsupported or fabricated claims "
        "beyond the Context/Expected Output, and 0.0 if it contains clear hallucinations."
    ),
    EvaluatorType.TOOL_CALL_ACCURACY: (
        "Evaluate Tool-Call Accuracy: Compare the actual tool calls against Expected Tool Calls. "
        "1.0 = exact right tools and arguments, 0.0 = wrong or missing tool calls."
    ),
}


class LLMJudgeEvaluator(BaseEvaluator):
    """Grades model outputs using an LLM judge and Pydantic-validated JSON verdicts."""

    def __init__(self, evaluator_type: EvaluatorType, judge_provider: BaseLLMProvider) -> None:
        if evaluator_type not in RUBRIC_DESCRIPTIONS:
            raise ValueError(f"Unsupported LLM judge evaluator type: {evaluator_type}")
        self.evaluator_type = evaluator_type
        self.judge_provider = judge_provider

    async def evaluate(
        self,
        item: DatasetItem,
        response: LLMResponse,
        spec: EvaluatorSpec,
    ) -> EvaluatorScore:
        rubric = RUBRIC_DESCRIPTIONS[self.evaluator_type]
        system_prompt = (
            "You are an impartial, strict LLM evaluation judge. "
            "Follow the rubric below and return ONLY a JSON object with keys "
            '"score" (float between 0.0 and 1.0) and "reason" (concise string explanation).\n\n'
            f"Rubric: {rubric}"
        )

        context_block = "\n".join(f"- {chunk}" for chunk in item.context) if item.context else "(none)"
        parts = [
            f"Question: {item.input}",
            f"Context:\n{context_block}",
            f"Answer: {response.output}",
        ]
        if item.expected_output:
            parts.append(f"Expected Output: {item.expected_output}")
        if self.evaluator_type == EvaluatorType.TOOL_CALL_ACCURACY:
            parts.append(f"Expected Tool Calls: {json.dumps(item.expected_tool_calls or [])}")
            parts.append(f"Actual Tool Calls: {json.dumps(response.tool_calls)}")

        user_prompt = "\n\n".join(parts)

        judge_resp = await self.judge_provider.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=512,
            json_mode=True,
        )

        verdict = _parse_judge_verdict(judge_resp.output)
        return EvaluatorScore(
            evaluator=self.evaluator_type,
            score=verdict.score,
            passed=verdict.score >= spec.threshold,
            reason=verdict.reason,
        )


def _parse_judge_verdict(raw_output: str) -> JudgeVerdict:
    """Parse and validate JSON verdict from judge model output."""
    text = raw_output.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        text = match.group(0)
    data = json.loads(text)
    return JudgeVerdict.model_validate(data)
