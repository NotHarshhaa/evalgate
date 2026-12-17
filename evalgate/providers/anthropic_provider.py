"""Anthropic Messages API async adapter."""

from __future__ import annotations

import time
from typing import Any

import httpx

from evalgate.core.models import LLMResponse
from evalgate.providers.base import BaseLLMProvider, estimate_cost_usd


class AnthropicProvider(BaseLLMProvider):
    """Async adapter for Anthropic Messages API."""

    BASE_URL = "https://api.anthropic.com/v1/messages"

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-5-haiku-latest",
        timeout_s: float = 30.0,
    ) -> None:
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
        effective_system = system_prompt
        if json_mode:
            effective_system = f"{system_prompt}\nRespond ONLY with a valid JSON object."

        payload: dict[str, Any] = {
            "model": self.model,
            "system": effective_system,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if extra_params:
            payload.update(extra_params)

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(self.BASE_URL, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - start) * 1000.0

        content_blocks = data.get("content") or []
        text = "".join(block.get("text", "") for block in content_blocks if block.get("type") == "text")

        usage = data.get("usage", {})
        in_tokens = int(usage.get("input_tokens", 0))
        out_tokens = int(usage.get("output_tokens", 0))

        return LLMResponse(
            output=text,
            ttft_ms=latency_ms,
            latency_ms=latency_ms,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=estimate_cost_usd(self.model, in_tokens, out_tokens),
            raw=data,
        )
