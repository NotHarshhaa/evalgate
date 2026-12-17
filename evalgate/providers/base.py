"""Base LLM provider interface, pricing table, and factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from evalgate.core.config import Settings, get_settings
from evalgate.core.models import LLMResponse, ProviderName

# Approximate USD per 1M tokens (input, output) for cost tracking
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "mock-model": (0.0, 0.0),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a completion given model name and token counts."""
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.50, 1.50))
    return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000, 8)


class BaseLLMProvider(ABC):
    """Unified async interface for LLM providers."""

    def __init__(self, model: str, timeout_s: float = 30.0) -> None:
        self.model = model
        self.timeout_s = timeout_s

    @abstractmethod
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
        """Execute a completion request and return a normalized LLMResponse."""


def get_provider(
    provider: ProviderName | str,
    model: str,
    *,
    timeout_s: float = 30.0,
    settings: Settings | None = None,
) -> BaseLLMProvider:
    """Instantiate a provider adapter by name."""
    from evalgate.providers.anthropic_provider import AnthropicProvider
    from evalgate.providers.gemini_provider import GeminiProvider
    from evalgate.providers.mock_provider import MockProvider
    from evalgate.providers.openai_provider import OpenAIProvider

    cfg = settings or get_settings()
    name = ProviderName(provider)

    if name == ProviderName.OPENAI:
        if not cfg.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured.")
        return OpenAIProvider(api_key=cfg.openai_api_key, model=model, timeout_s=timeout_s)

    if name == ProviderName.GEMINI:
        if not cfg.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")
        return GeminiProvider(api_key=cfg.gemini_api_key, model=model, timeout_s=timeout_s)

    if name == ProviderName.ANTHROPIC:
        if not cfg.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not configured.")
        return AnthropicProvider(api_key=cfg.anthropic_api_key, model=model, timeout_s=timeout_s)

    if name == ProviderName.MOCK:
        return MockProvider(model=model, timeout_s=timeout_s)

    raise ValueError(f"Unsupported provider: {provider}")
