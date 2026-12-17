"""Deterministic mock LLM provider for offline testing and CI demos."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from evalgate.core.models import LLMResponse
from evalgate.providers.base import BaseLLMProvider


class MockProvider(BaseLLMProvider):
    """Simulates target model responses and structured LLM-as-a-Judge grading offline."""

    def __init__(
        self,
        model: str = "mock-model",
        timeout_s: float = 30.0,
        simulated_latency_ms: float = 15.0,
        canned_responses: dict[str, str] | None = None,
    ) -> None:
        super().__init__(model=model, timeout_s=timeout_s)
        self.simulated_latency_ms = simulated_latency_ms
        self.canned_responses = canned_responses or {}

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
        extra_params: dict[str, Any] | None = None,
    ) -> LLMResponse:
        await asyncio.sleep(self.simulated_latency_ms / 1000.0)

        if json_mode and "rubric" in system_prompt.lower():
            output = self._mock_judge_response(user_prompt)
        elif user_prompt in self.canned_responses:
            output = self.canned_responses[user_prompt]
        else:
            output = self._extract_context_answer(user_prompt)

        in_tokens = max(1, len(user_prompt.split()) + len(system_prompt.split()))
        out_tokens = max(1, len(output.split()))
        return LLMResponse(
            output=output,
            ttft_ms=self.simulated_latency_ms * 0.4,
            latency_ms=self.simulated_latency_ms,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=round((in_tokens * 0.15 + out_tokens * 0.60) / 1_000_000, 8),
        )

    def _extract_context_answer(self, user_prompt: str) -> str:
        """Return a grounded answer using any context block in the prompt."""
        match = re.search(r"Context:\s*(.*?)\s*(?:Question:|Input:|$)", user_prompt, re.DOTALL | re.IGNORECASE)
        if match and match.group(1).strip():
            return match.group(1).strip().splitlines()[0].lstrip("- ").strip()
        return f"Processed response for: {user_prompt[:120]}"

    def _mock_judge_response(self, user_prompt: str) -> str:
        """Score based on token overlap between answer and context/question."""
        answer_match = re.search(r"Answer:\s*(.*?)(?:\n[A-Z][a-z]+:|$)", user_prompt, re.DOTALL)
        context_match = re.search(r"Context:\s*(.*?)(?:\n[A-Z][a-z]+:|$)", user_prompt, re.DOTALL)
        question_match = re.search(r"Question:\s*(.*?)(?:\n[A-Z][a-z]+:|$)", user_prompt, re.DOTALL)

        answer = (answer_match.group(1).strip() if answer_match else "").lower()
        reference = (
            (context_match.group(1).strip() if context_match else "")
            or (question_match.group(1).strip() if question_match else "")
        ).lower()

        answer_tokens = set(re.findall(r"\w+", answer))
        ref_tokens = set(re.findall(r"\w+", reference))

        if not answer_tokens:
            score = 0.0
            reason = "Empty answer provided."
        elif not ref_tokens:
            score = 0.85
            reason = "Answer provided without contradicting reference."
        else:
            overlap = len(answer_tokens & ref_tokens) / max(1, len(answer_tokens))
            score = round(min(1.0, 0.5 + overlap * 0.5), 2)
            reason = f"Token overlap with reference is {overlap:.2f}; answer is grounded."

        return json.dumps({"score": score, "reason": reason})
