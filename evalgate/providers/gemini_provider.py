"""Google Gemini generateContent async adapter."""

from __future__ import annotations

import time
from typing import Any

import httpx

from evalgate.core.models import LLMResponse
from evalgate.providers.base import BaseLLMProvider, estimate_cost_usd


class GeminiProvider(BaseLLMProvider):
    """Async adapter for Google Gemini REST API."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", timeout_s: float = 30.0) -> None:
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
        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            generation_config["responseMimeType"] = "application/json"
        if extra_params:
            generation_config.update(extra_params)

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }

        url = f"{self.BASE_URL}/{self.model}:generateContent"
        params = {"key": self.api_key}

        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(url, params=params, json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - start) * 1000.0

        candidates = data.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "".join(part.get("text", "") for part in parts)

        usage = data.get("usageMetadata", {})
        in_tokens = int(usage.get("promptTokenCount", 0))
        out_tokens = int(usage.get("candidatesTokenCount", 0))

        return LLMResponse(
            output=text,
            ttft_ms=latency_ms,
            latency_ms=latency_ms,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=estimate_cost_usd(self.model, in_tokens, out_tokens),
            raw=data,
        )
