"""Groq API LLM client with latency tracking and explicit offline mode detection."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from preppilot.config import Settings

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LLMResponse:
    """Unified output from the LLM provider."""

    text: str
    model: str
    provider: str  # "groq" | "offline_extractive"
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def parse_json_object(raw: str) -> dict[str, Any] | None:
    """Best-effort strict JSON object extraction from an LLM response."""
    if not raw:
        return None
    stripped = raw.strip()
    candidates = [stripped]
    fence_match = _JSON_FENCE_RE.search(stripped)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])

    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


class GroqLLMClient:
    """Thin wrapper around the official Groq Python SDK."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.api_key = (settings.groq_api_key or "").strip()
        self.model = settings.groq_model
        self._client: Any | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def update_key(self, api_key: str, model: str | None = None) -> None:
        """Allow runtime key/model updates from the UI without restarting the server."""
        self.api_key = api_key.strip()
        if model:
            self.model = model.strip()
        self._client = None

    def _get_client(self) -> Any:
        if not self.is_configured:
            raise RuntimeError("GROQ_API_KEY is not configured.")
        if self._client is None:
            from groq import Groq

            self._client = Groq(api_key=self.api_key)
        return self._client

    def list_chat_models(self) -> list[str]:
        """Fetch live chat-capable model IDs available to the configured Groq API key."""
        client = self._get_client()
        excluded = ("whisper", "guard", "tts", "orpheus", "embed", "rerank", "safeguard", "prompt-guard")
        models: list[str] = []
        for entry in client.models.list().data:
            model_id = getattr(entry, "id", "") or ""
            low = model_id.lower()
            if not model_id or any(tag in low for tag in excluded):
                continue
            models.append(model_id)
        # Put recommended production defaults first when present
        preferred = ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant")
        return sorted(
            set(models),
            key=lambda m: (0 if m in preferred else 1, preferred.index(m) if m in preferred else 0, m),
        )

    def generate(
        self,
        *,
        prompt: str,
        system_prompt: str = "You are PrepPilot, a precise technical interview assistant.",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a chat completion request to Groq API and measure latency."""
        client = self._get_client()
        t0 = time.perf_counter()
        completion = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=(
                temperature if temperature is not None else self.settings.groq_temperature
            ),
            max_tokens=(
                max_tokens if max_tokens is not None else self.settings.groq_max_tokens
            ),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = (completion.choices[0].message.content or "").strip()
        usage = getattr(completion, "usage", None)
        return LLMResponse(
            text=text,
            model=self.model,
            provider="groq",
            latency_ms=latency_ms,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )

    def generate_json(
        self,
        *,
        prompt: str,
        system_prompt: str = "You return strictly valid JSON matching the requested schema.",
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> tuple[dict[str, Any] | None, LLMResponse]:
        """Request structured JSON output from Groq and parse it safely."""
        response = self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return parse_json_object(response.text), response
