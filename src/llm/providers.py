"""
Multi-provider LLM abstraction layer.

Supports Ollama, Groq, OpenRouter, and generic OpenAI-compatible APIs behind a
unified interface with retries, timeouts, provider fallback, token/cost
tracking, streaming, and LangChain tool-calling compatibility.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import os
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence

import requests

from ..utils import LoggerMixin, get_logger

logger = get_logger(__name__)

# Approximate USD per 1M tokens (input, output) for common hosted models.
MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "mixtral-8x7b-32768": (0.24, 0.24),
    "gemma2-9b-it": (0.20, 0.20),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "anthropic/claude-3.5-sonnet": (3.00, 15.00),
}


@dataclass
class LLMUsage:
    """Token usage and estimated cost for an LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
        }


@dataclass
class LLMResponse:
    """Standardized response from any LLMProvider."""

    text: str
    provider: str
    model: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "provider": self.provider,
            "model": self.model,
            "usage": self.usage.to_dict(),
            "latency_ms": round(self.latency_ms, 2),
        }


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for known hosted models (0.0 for local/unknown)."""
    rates = MODEL_PRICING_PER_1M.get(model)
    if not rates:
        return 0.0
    in_rate, out_rate = rates
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0


class LLMProvider(ABC, LoggerMixin):
    """Common interface for all LLM generation providers."""

    provider_name: str = "base"

    def __init__(
        self,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        max_retries: int = 2,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Generate a complete response."""

    @abstractmethod
    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """Yield response text chunks as they are generated."""

    @abstractmethod
    def get_chat_model(
        self,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Any:
        """Return a LangChain BaseChatModel supporting bind_tools() and stream()."""

    def _run_with_retries(self, fn):
        last_exc = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0**attempt * 0.25, 2.0))
        raise last_exc


class OpenAICompatibleProvider(LLMProvider):
    """Provider for any OpenAI-compatible chat completions endpoint."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        max_retries: int = 2,
        default_headers: Optional[Dict[str, str]] = None,
    ):
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
        )
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url if base_url is not None else os.getenv("OPENAI_BASE_URL") or None
        self.default_headers = default_headers or {}

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json", **self.default_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _endpoint(self) -> str:
        base = (self.base_url or "https://api.openai.com/v1").rstrip("/")
        return f"{base}/chat/completions"

    @staticmethod
    def _build_messages(prompt: str, system_prompt: Optional[str]) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        if not self.api_key and self.provider_name != "ollama":
            raise RuntimeError(f"API key is required for provider '{self.provider_name}'")

        started = time.perf_counter()
        payload = {
            "model": self.model,
            "messages": self._build_messages(prompt, system_prompt),
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "stream": False,
        }

        def _call():
            resp = requests.post(
                self._endpoint(),
                headers=self._headers(),
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()

        data = self._run_with_retries(_call)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text = (message.get("content") or "").strip()

        raw_usage = data.get("usage") or {}
        prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
        completion_tokens = int(raw_usage.get("completion_tokens") or 0)
        total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        model_id = data.get("model") or self.model

        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=model_id,
            usage=LLMUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=estimate_cost(model_id, prompt_tokens, completion_tokens),
            ),
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        if not self.api_key and self.provider_name != "ollama":
            raise RuntimeError(f"API key is required for provider '{self.provider_name}'")

        import json

        payload = {
            "model": self.model,
            "messages": self._build_messages(prompt, system_prompt),
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "stream": True,
        }

        with requests.post(
            self._endpoint(),
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
            stream=True,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except ValueError:
                    continue
                delta = ((event.get("choices") or [{}])[0].get("delta") or {}).get("content")
                if delta:
                    yield delta

    def get_chat_model(
        self,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Any:
        from langchain_openai import ChatOpenAI

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "api_key": self.api_key or "ollama",
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }
        if self.base_url:
            kwargs["base_url"] = self.base_url
        if self.default_headers:
            kwargs["default_headers"] = self.default_headers
        return ChatOpenAI(**kwargs)


class GroqProvider(OpenAICompatibleProvider):
    """Hosted fast inference via Groq's OpenAI-compatible API."""

    provider_name = "groq"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        max_retries: int = 2,
    ):
        resolved_model = model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        resolved_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")
        super().__init__(
            model=resolved_model,
            api_key=resolved_key,
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
        )


class OpenRouterProvider(OpenAICompatibleProvider):
    """Multi-model hosted inference via OpenRouter."""

    provider_name = "openrouter"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        max_retries: int = 2,
    ):
        resolved_model = model or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
        resolved_key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        headers = {}
        referer = os.getenv("OPENROUTER_SITE_URL", "")
        title = os.getenv("OPENROUTER_APP_NAME", "Multimodal-RAG")
        if referer:
            headers["HTTP-Referer"] = referer
        if title:
            headers["X-Title"] = title
        super().__init__(
            model=resolved_model,
            api_key=resolved_key,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            default_headers=headers,
        )


class OllamaProvider(OpenAICompatibleProvider):
    """Local Ollama inference provider using Ollama's OpenAI-compatible and native APIs."""

    provider_name = "ollama"

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        max_retries: int = 1,
    ):
        resolved_model = model or os.getenv("OLLAMA_MODEL", "qwen2:1.5b")
        host = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        if not host.endswith("/v1"):
            v1_url = f"{host}/v1"
        else:
            v1_url = host
        super().__init__(
            model=resolved_model,
            api_key="ollama",
            base_url=v1_url,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
        )
        self.ollama_host = host[:-3] if host.endswith("/v1") else host

    def is_available(self) -> bool:
        try:
            resp = requests.get(f"{self.ollama_host}/api/tags", timeout=2)
            return resp.status_code == 200
        except Exception:
            return False


class LLMProviderChain(LLMProvider):
    """Executes against a primary provider and falls back sequentially on error."""

    provider_name = "fallback_chain"

    def __init__(self, providers: Sequence[LLMProvider]):
        if not providers:
            raise ValueError("LLMProviderChain requires at least one provider")
        self.providers = list(providers)
        primary = self.providers[0]
        super().__init__(
            model=primary.model,
            temperature=primary.temperature,
            max_tokens=primary.max_tokens,
            timeout=primary.timeout,
            max_retries=primary.max_retries,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        errors: List[str] = []
        for provider in self.providers:
            try:
                return provider.generate(
                    prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception as exc:
                self.logger.warning(f"Provider {provider.provider_name} failed: {exc}")
                errors.append(f"{provider.provider_name}: {exc}")
        raise RuntimeError("All LLM providers failed: " + "; ".join(errors))

    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        errors: List[str] = []
        for provider in self.providers:
            emitted = False
            try:
                for chunk in provider.stream(
                    prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ):
                    emitted = True
                    yield chunk
                return
            except Exception as exc:
                self.logger.warning(f"Streaming provider {provider.provider_name} failed: {exc}")
                errors.append(f"{provider.provider_name}: {exc}")
                if emitted:
                    raise
        raise RuntimeError("All streaming LLM providers failed: " + "; ".join(errors))

    def get_chat_model(
        self,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Any:
        return self.providers[0].get_chat_model(temperature=temperature, max_tokens=max_tokens)


def _build_single_provider(
    name: str,
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout: float = 60.0,
) -> LLMProvider:
    normalized = name.strip().lower()
    if normalized == "groq":
        return GroqProvider(
            model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout
        )
    if normalized == "openrouter":
        return OpenRouterProvider(
            model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout
        )
    if normalized in {"openai", "openai_compatible"}:
        return OpenAICompatibleProvider(
            model=model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    if normalized == "ollama":
        return OllamaProvider(
            model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout
        )
    raise ValueError(f"Unsupported LLM provider: {name!r}")


def create_llm_provider(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout: float = 60.0,
    fallbacks: Optional[Sequence[str]] = None,
) -> Optional[LLMProvider]:
    """
    Build an LLMProvider (or LLMProviderChain) from explicit arguments or LLM_PROVIDER.

    Returns None when no external provider is configured and local HuggingFace
    fallback should be handled by RAGPipeline.
    """
    selected = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower()
    if not selected or selected in {"hf", "huggingface", "local"}:
        return None

    primary = _build_single_provider(
        selected,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )

    fallback_names = list(fallbacks or [])
    if not fallback_names:
        env_fallbacks = os.getenv("LLM_FALLBACK_PROVIDERS", "")
        fallback_names = [item.strip() for item in env_fallbacks.split(",") if item.strip()]

    if not fallback_names:
        return primary

    chain: List[LLMProvider] = [primary]
    for fb_name in fallback_names:
        if fb_name.lower() == selected:
            continue
        chain.append(
            _build_single_provider(
                fb_name,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )
        )
    return LLMProviderChain(chain) if len(chain) > 1 else primary
