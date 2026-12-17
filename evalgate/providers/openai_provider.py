"""OpenAI Chat Completions async adapter."""

from __future__ import annotations

import time
from typing import Any

import httpx

from evalgate.core.models import LLMResponse
from evalgate.providers.base import BaseLLMProvider, estimate_cost_usd


class OpenAIProvider(BaseLLMProvider):
    """Async adapter for OpenAI Chat Completions API."""

    BASE_URL = "https://api.openai.com/v1/chat/completions"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", timeout_s: float = 30.0) -> None:
        super().__init__(model=model, timeout_s=timeout_s)
        self.api_key = api_key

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
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if extra_params:
            payload.update(extra_params)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(self.BASE_URL, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - start) * 1000.0

        choice = data["choices"][0]["message"]
        usage = data.get("usage", {})
        in_tokens = int(usage.get("prompt_tokens", 0))
        out_tokens = int(usage.get("completion_tokens", 0))

        return LLMResponse(
            output=choice.get("content") or "",
            tool_calls=choice.get("tool_calls") or [],
            ttft_ms=latency_ms,
            latency_ms=latency_ms,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=estimate_cost_usd(self.model, in_tokens, out_tokens),
            raw=data,
        )
