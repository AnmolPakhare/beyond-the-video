"""The available providers and how to create each one."""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

from .base import LLMClient
from .claude import ClaudeLLM
from .gemini import GeminiLLM
from .nvidia import NvidiaLLM
from .ollama import OllamaLLM
from .openai import OpenAILLM


@dataclass(frozen=True)
class LLMSettings:
    model: str
    max_calls: int = 40
    api_key: str | None = None
    ollama_context: int = 12288


@dataclass(frozen=True)
class Provider:
    """One --provider choice. Adding a provider means adding a client class and an entry in PROVIDERS."""

    create: Callable[[LLMSettings], LLMClient]
    model_variable: str
    key_variable: str | None = None  # None if the provider needs no API key.
    default_model: str | None = None


PROVIDERS = {
    "openai": Provider(lambda options: OpenAILLM(options.api_key, options.model, options.max_calls),
                       "OPENAI_MODEL", "OPENAI_API_KEY"),
    "gemini": Provider(lambda options: GeminiLLM(options.api_key, options.model, options.max_calls),
                       "GEMINI_MODEL", "GEMINI_API_KEY"),
    "claude": Provider(lambda options: ClaudeLLM(options.api_key, options.model, options.max_calls),
                       "CLAUDE_MODEL", "ANTHROPIC_API_KEY", "claude-haiku-5-5"),
    "nvidia": Provider(lambda options: NvidiaLLM(options.api_key, options.model, options.max_calls,
                                                 os.environ.get("NVIDIA_BASE_URL")
                                                 or "https://integrate.api.nvidia.com/v1"),
                       "NVIDIA_MODEL", "NVIDIA_API_KEY", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    "ollama": Provider(lambda options: OllamaLLM(options.model, options.max_calls,
                                                 os.environ.get("OLLAMA_HOST") or "http://localhost:11434",
                                                 options.ollama_context),
                       "OLLAMA_MODEL"),
}
