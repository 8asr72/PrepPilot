"""Groq API LLM, Vision OCR, and Whisper Audio client with retry/backoff and latency tracking."""

from __future__ import annotations

import base64
import json
import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from preppilot.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T")

MAX_WHISPER_BYTES = 25 * 1024 * 1024  # 25 MB Groq Whisper upload limit


@dataclass(slots=True)
class LLMResponse:
    """Unified output from the LLM/vision/audio provider."""

    text: str
    model: str
    provider: str  # "groq" | "groq_vision" | "groq_whisper" | "offline_extractive"
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_PAGE_MARKER_RE = re.compile(r"===\s*PAGE\s+(\d+)\s*===", re.IGNORECASE)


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


def _extract_retry_after(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    if resp is not None:
        headers = getattr(resp, "headers", None) or {}
        val = headers.get("retry-after") or headers.get("Retry-After")
        if val:
            try:
                return max(0.2, min(30.0, float(val)))
            except ValueError:
                pass
    return None


def _is_daily_quota_error(exc: Exception) -> bool:
    """Return True for daily quota exhaustion (TPD/RPD), which retrying won't clear quickly."""
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("tokens per day", "(tpd)", "requests per day", "(rpd)", "per day")
    )


def _is_retryable_error(exc: Exception) -> bool:
    if _is_daily_quota_error(exc):
        return False
    status = getattr(exc, "status_code", None)
    if status in (408, 429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("429", "rate limit", "rate_limit", "too many requests", "timeout", "temporarily unavailable", "503", "502", "504")
    )


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_retries: int = 4,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Execute an API call with jittered exponential backoff on 429/transient errors."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not _is_retryable_error(exc):
                raise
            retry_after = _extract_retry_after(exc)
            delay = (
                retry_after
                if retry_after is not None
                else min(25.0, base_delay * (2 ** attempt) + random.uniform(0.05, 0.45))
            )
            logger.warning(
                "Retryable Groq error (%s); retrying attempt %d/%d in %.2fs",
                exc,
                attempt + 1,
                max_retries,
                delay,
            )
            sleep_fn(delay)
            attempt += 1


def parse_batched_page_output(text: str, expected_pages: list[int]) -> dict[int, str]:
    """Split a batched vision response marked with '=== PAGE N ===' into per-page text."""
    matches = list(_PAGE_MARKER_RE.finditer(text))
    if not matches:
        if len(expected_pages) == 1 and text.strip():
            return {expected_pages[0]: text.strip()}
        return {}

    expected_set = set(expected_pages)
    results: dict[int, str] = {}
    for idx, m in enumerate(matches):
        page_num = int(m.group(1))
        if page_num not in expected_set:
            continue
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            results[page_num] = body
    return results


class GroqLLMClient:
    """Thin wrapper around the official Groq Python SDK with retry/backoff."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.api_key = (settings.groq_api_key or "").strip()
        self.model = settings.groq_model
        self.vision_model = settings.groq_vision_model
        self.audio_model = settings.groq_audio_model
        self.max_retries = settings.vision_max_retries
        self._client: Any | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def update_key(
        self,
        api_key: str,
        model: str | None = None,
        vision_model: str | None = None,
        audio_model: str | None = None,
    ) -> None:
        """Allow runtime key/model updates from the UI without restarting the server."""
        self.api_key = api_key.strip()
        if model:
            self.model = model.strip()
        if vision_model:
            self.vision_model = vision_model.strip()
        if audio_model:
            self.audio_model = audio_model.strip()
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
        excluded = (
            "whisper", "guard", "tts", "orpheus", "embed",
            "rerank", "safeguard", "prompt-guard",
        )
        models: list[str] = []
        for entry in client.models.list().data:
            model_id = getattr(entry, "id", "") or ""
            low = model_id.lower()
            if not model_id or any(tag in low for tag in excluded):
                continue
            models.append(model_id)
        preferred = ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant")
        return sorted(
            set(models),
            key=lambda m: (0 if m in preferred else 1, preferred.index(m) if m in preferred else 0, m),
        )

    def _fallback_models(self, primary: str, *, web_search: bool = False) -> list[str]:
        pool = (
            ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
            if web_search
            else ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant")
        )
        return [m for m in pool if m.lower() != primary.lower()]

    def generate(
        self,
        *,
        prompt: str,
        system_prompt: str = "You are PrepPilot, a precise technical interview assistant.",
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        model_override: str | None = None,
    ) -> LLMResponse:
        """Send a chat completion request to Groq API with retry/backoff and TPD fallback."""
        client = self._get_client()
        primary = model_override or self.model
        candidates = [primary, *self._fallback_models(primary)]
        last_exc: Exception | None = None
        for idx, model_id in enumerate(candidates):
            t0 = time.perf_counter()
            req_kwargs: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                "temperature": (
                    temperature if temperature is not None else self.settings.groq_temperature
                ),
                "max_tokens": (
                    max_tokens if max_tokens is not None else self.settings.groq_max_tokens
                ),
            }
            if response_format is not None:
                req_kwargs["response_format"] = response_format
            eff = reasoning_effort
            if eff is None and response_format is not None and "gpt-oss" in model_id.lower():
                # Keep reasoning compact on structured JSON calls so output isn't truncated.
                eff = "low"
            if eff is not None and "gpt-oss" in model_id.lower():
                req_kwargs["reasoning_effort"] = eff

            try:
                try:
                    completion = call_with_retry(
                        lambda kw=req_kwargs: client.chat.completions.create(**kw),
                        max_retries=self.max_retries,
                    )
                except Exception as inner_exc:
                    msg_low = str(inner_exc).lower()
                    # Gracefully drop optional JSON/reasoning params if a model rejects them.
                    if (
                        "response_format" in req_kwargs or "reasoning_effort" in req_kwargs
                    ) and any(
                        tok in msg_low
                        for tok in ("response_format", "reasoning_effort", "json_validate_failed", "unsupported")
                    ):
                        clean_kwargs = {
                            k: v
                            for k, v in req_kwargs.items()
                            if k not in ("response_format", "reasoning_effort")
                        }
                        completion = call_with_retry(
                            lambda kw=clean_kwargs: client.chat.completions.create(**kw),
                            max_retries=self.max_retries,
                        )
                    else:
                        raise
                latency_ms = (time.perf_counter() - t0) * 1000.0
                text = (completion.choices[0].message.content or "").strip()
                usage = getattr(completion, "usage", None)
                return LLMResponse(
                    text=text,
                    model=model_id,
                    provider="groq",
                    latency_ms=latency_ms,
                    prompt_tokens=getattr(usage, "prompt_tokens", None),
                    completion_tokens=getattr(usage, "completion_tokens", None),
                )
            except Exception as exc:
                last_exc = exc
                if _is_daily_quota_error(exc) and idx + 1 < len(candidates):
                    logger.warning(
                        "Model '%s' hit daily Groq quota; falling back to '%s'.",
                        model_id,
                        candidates[idx + 1],
                    )
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def generate_json(
        self,
        *,
        prompt: str,
        system_prompt: str = "You return strictly valid JSON matching the requested schema.",
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> tuple[dict[str, Any] | None, LLMResponse]:
        """Request structured JSON output from Groq, enforcing JSON mode and fallback on empty/bad JSON."""
        if "json" not in system_prompt.lower() and "json" not in prompt.lower():
            system_prompt = system_prompt + " Output valid JSON."
        response = self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        parsed = parse_json_object(response.text)
        if parsed is not None:
            return parsed, response

        # Fallback once to a non-reasoning / alternate model when a model returns empty or truncated JSON.
        backup_candidates = [
            m
            for m in ("llama-3.1-8b-instant", "openai/gpt-oss-20b")
            if m.lower() != response.model.lower()
        ]
        if backup_candidates:
            backup = backup_candidates[0]
            logger.warning(
                "Model '%s' returned empty/non-JSON output (%d chars); retrying JSON generation on '%s'.",
                response.model,
                len(response.text),
                backup,
            )
            try:
                retry_resp = self.generate(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                    model_override=backup,
                )
                retry_parsed = parse_json_object(retry_resp.text)
                if retry_parsed is not None:
                    return retry_parsed, retry_resp
                return None, retry_resp
            except Exception as exc:
                logger.warning("Backup JSON generation on '%s' failed: %s", backup, exc)
        return None, response

    def transcribe_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/jpeg",
        context_hint: str = "",
        max_tokens: int = 3000,
    ) -> LLMResponse:
        """Transcribe a single handwritten/scanned image via Groq vision with retry."""
        client = self._get_client()
        b64 = base64.b64encode(image_bytes).decode("ascii")
        hint_line = f"Document context: {context_hint}\n" if context_hint else ""
        prompt = (
            f"{hint_line}"
            "Transcribe ALL content visible in this image accurately and completely in reading order.\n"
            "Rules:\n"
            "1. Extract every heading, paragraph, bullet point, table row, code snippet, and label verbatim.\n"
            "2. Preserve mathematical formulas clearly using readable notation or LaTeX (e.g., sigma(x) = 1 / (1 + e^-x), dL/dW).\n"
            "3. For any diagram, flowchart, arrow sequence, or graph, include a concise factual description prefixed with '[Diagram: ...]' capturing labels, axes, direction, and shape.\n"
            "4. If a handwritten word or symbol is genuinely unreadable, write [illegible] instead of guessing.\n"
            "5. Do NOT summarize, omit sections, or add commentary."
        )
        t0 = time.perf_counter()
        completion = call_with_retry(
            lambda: client.chat.completions.create(
                model=self.vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                            },
                        ],
                    }
                ],
                temperature=0.0,
                max_tokens=max_tokens,
            ),
            max_retries=self.max_retries,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = (completion.choices[0].message.content or "").strip()
        usage = getattr(completion, "usage", None)
        return LLMResponse(
            text=text,
            model=self.vision_model,
            provider="groq_vision",
            latency_ms=latency_ms,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )

    def transcribe_images_batch(
        self,
        images: list[tuple[bytes, str, int]],
        *,
        context_hint: str = "",
        max_tokens: int = 4096,
    ) -> dict[int, str]:
        """Transcribe 2-3 images in one Groq vision request using '=== PAGE N ===' markers."""
        if not images:
            return {}
        if len(images) == 1:
            img_b, mime, pnum = images[0]
            resp = self.transcribe_image(
                img_b, mime_type=mime, context_hint=f"{context_hint}, page {pnum}"
            )
            return {pnum: resp.text} if resp.text else {}

        client = self._get_client()
        expected = [pnum for _, _, pnum in images]
        marker_guide = ", ".join(f"=== PAGE {p} ===" for p in expected)
        hint_line = f"Document context: {context_hint}\n" if context_hint else ""
        content_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"{hint_line}"
                    f"You are given {len(images)} scanned/handwritten pages in order: {expected}.\n"
                    f"Transcribe ALL content from EVERY image verbatim in reading order. Start each page's section strictly with its exact marker: {marker_guide}.\n"
                    "Rules:\n"
                    "1. Preserve every heading, bullet, table row, code snippet, and label verbatim.\n"
                    "2. Preserve mathematical formulas clearly using readable notation or LaTeX.\n"
                    "3. Describe diagrams, flowcharts, and graphs concisely using '[Diagram: ...]'.\n"
                    "4. Mark genuinely unreadable handwriting as [illegible] instead of guessing.\n"
                    "5. Do NOT summarize, skip a page, or add commentary."
                ),
            }
        ]
        for img_b, mime, pnum in images:
            b64 = base64.b64encode(img_b).decode("ascii")
            content_parts.append({"type": "text", "text": f"Image for PAGE {pnum}:"})
            content_parts.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
            )

        completion = call_with_retry(
            lambda: client.chat.completions.create(
                model=self.vision_model,
                messages=[{"role": "user", "content": content_parts}],
                temperature=0.0,
                max_tokens=max_tokens,
            ),
            max_retries=self.max_retries,
        )
        raw_text = (completion.choices[0].message.content or "").strip()
        return parse_batched_page_output(raw_text, expected)

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        *,
        filename: str,
    ) -> LLMResponse:
        """Transcribe audio or video files (<=25 MB) using Groq Whisper."""
        if len(audio_bytes) > MAX_WHISPER_BYTES:
            size_mb = len(audio_bytes) / (1024 * 1024)
            raise ValueError(
                f"Audio/video file is {size_mb:.1f} MB, exceeding Groq Whisper's 25 MB limit. "
                "Please trim or compress it before uploading."
            )
        client = self._get_client()
        t0 = time.perf_counter()
        result = call_with_retry(
            lambda: client.audio.transcriptions.create(
                model=self.audio_model,
                file=(filename, audio_bytes),
                response_format="text",
            ),
            max_retries=self.max_retries,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = (result if isinstance(result, str) else getattr(result, "text", "")).strip()
        return LLMResponse(
            text=text,
            model=self.audio_model,
            provider="groq_whisper",
            latency_ms=latency_ms,
        )

    def web_search(
        self,
        *,
        prompt: str,
        model: str | None = None,
        max_tokens: int = 1600,
    ) -> dict[str, Any]:
        """Run Groq built-in server-side browser_search and return verified tool URLs."""
        client = self._get_client()
        primary = model or self.model
        if "gpt-oss" not in primary.lower():
            primary = "openai/gpt-oss-120b"
        candidates = [primary, *self._fallback_models(primary, web_search=True)]

        completion = None
        chosen = primary
        latency_ms = 0.0
        for idx, model_id in enumerate(candidates):
            chosen = model_id
            t0 = time.perf_counter()
            try:
                completion = call_with_retry(
                    lambda m=model_id: client.chat.completions.create(
                        model=m,
                        messages=[{"role": "user", "content": prompt}],
                        tools=[{"type": "browser_search"}],
                        tool_choice="required",
                        temperature=0.2,
                        max_tokens=max_tokens,
                    ),
                    max_retries=min(2, self.max_retries),
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                break
            except Exception as exc:
                if _is_daily_quota_error(exc) and idx + 1 < len(candidates):
                    logger.warning(
                        "Web search model '%s' hit daily Groq quota; falling back to '%s'.",
                        model_id,
                        candidates[idx + 1],
                    )
                    continue
                raise
        assert completion is not None
        message = completion.choices[0].message
        content = (message.content or "").strip()

        verified_results: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        for tool in getattr(message, "executed_tools", None) or []:
            sr = getattr(tool, "search_results", None)
            if sr is not None:
                for item in getattr(sr, "results", None) or []:
                    url = (getattr(item, "url", None) or "").strip()
                    if url.startswith(("http://", "https://")) and url not in seen_urls:
                        seen_urls.add(url)
                        verified_results.append(
                            {
                                "title": (getattr(item, "title", None) or "").strip(),
                                "url": url,
                                "snippet": (getattr(item, "content", None) or "").strip()[:320],
                            }
                        )
            for item in getattr(tool, "browser_results", None) or []:
                url = (getattr(item, "url", None) or "").strip()
                if url.startswith(("http://", "https://")) and url not in seen_urls:
                    seen_urls.add(url)
                    verified_results.append(
                        {
                            "title": (getattr(item, "title", None) or "").strip(),
                            "url": url,
                            "snippet": (getattr(item, "content", None) or "").strip()[:320],
                        }
                    )

        return {
            "text": content,
            "verified_results": verified_results,
            "model": chosen,
            "provider": "groq_browser_search",
            "latency_ms": round(latency_ms, 2),
        }
