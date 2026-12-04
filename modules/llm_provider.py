"""Provider abstraction with a standard-library HTTP implementation."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Protocol
from urllib import error, request


class ProviderError(RuntimeError):
    """Raised when an LLM call fails or returns an unusable response."""


class LLMProvider(Protocol):
    def complete(self, prompt: str, *, system: str = "") -> str:
        """Return one model completion for the supplied prompt."""


@dataclass
class OpenAICompatibleProvider:
    """Small adapter for APIs exposing a chat-completions-compatible endpoint."""

    api_key: str
    model: str
    endpoint: str = "https://api.openai.com/v1/chat/completions"
    timeout_seconds: int = 60

    def complete(self, prompt: str, *, system: str = "") -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = json.dumps({"model": self.model, "messages": messages}).encode()
        http_request = request.Request(
            self.endpoint,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (error.URLError, error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            raise ProviderError(f"LLM request failed: {exc}") from exc
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("LLM response did not contain message content.") from exc
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("LLM returned an empty response.")
        return content.strip()


@dataclass
class GeminiProvider:
    """Adapter for Google's Gemini Generative Language REST API."""

    api_key: str
    model: str
    endpoint: str = "https://generativelanguage.googleapis.com/v1beta"
    timeout_seconds: int = 60

    def complete(self, prompt: str, *, system: str = "") -> str:
        contents = [{"role": "user", "parts": [{"text": prompt}]}]
        payload = {"contents": contents}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        endpoint = self.endpoint.rstrip("/")
        if "/models/" not in endpoint:
            endpoint = f"{endpoint}/models/{self.model}:generateContent"
        separator = "&" if "?" in endpoint else "?"
        http_request = request.Request(
            f"{endpoint}{separator}key={self.api_key}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise ProviderError(
                f"Gemini request failed ({exc.code}): {details}"
            ) from exc
        except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise ProviderError(f"Gemini request failed: {exc}") from exc
        try:
            parts = body["candidates"][0]["content"]["parts"]
            content = "".join(part["text"] for part in parts)
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("Gemini response did not contain text content.") from exc
        if not content.strip():
            raise ProviderError("Gemini returned an empty response.")
        return content.strip()


@dataclass
class TemplateProvider:
    """Deterministic local provider for demos and tests without an API."""

    def complete(self, prompt: str, *, system: str = "") -> str:
        return "[Local demo provider] Replace this response with a configured LLM."


def provider_from_environment() -> LLMProvider:
    """Build the configured provider, or return a clearly labeled local fallback."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    endpoint = os.getenv("LLM_ENDPOINT", "").strip()
    default_endpoints = {
        "groq": "https://api.groq.com/openai/v1/chat/completions",
        "openai": "https://api.openai.com/v1/chat/completions",
    }
    if api_key and model:
        if provider == "gemini" or "generativelanguage.googleapis.com" in endpoint:
            return GeminiProvider(
                api_key,
                model,
                endpoint or "https://generativelanguage.googleapis.com/v1beta",
            )
        endpoint = endpoint or default_endpoints.get(provider, default_endpoints["openai"])
        return OpenAICompatibleProvider(api_key, model, endpoint)
    return TemplateProvider()
