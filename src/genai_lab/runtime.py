from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv

DEFAULT_MODEL = "gemini-3.5-flash-lite"


@dataclass(frozen=True)
class LabConfig:
    """Configuration loaded from environment variables."""

    api_key: str
    model: str = DEFAULT_MODEL
    min_delay_seconds: float = 4.5

    @classmethod
    def from_env(cls) -> LabConfig:
        load_dotenv()
        return cls(
            api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            model=os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            min_delay_seconds=float(os.getenv("API_MIN_DELAY_SECONDS", "4.5")),
        )


class FreeTierGuard:
    """Enforces a hard per-run API call cap and minimum inter-call delay."""

    def __init__(
        self,
        max_calls: int,
        min_delay_seconds: float = 4.5,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_calls < 0:
            raise ValueError("max_calls must be >= 0")
        if min_delay_seconds < 0:
            raise ValueError("min_delay_seconds must be >= 0")
        self.max_calls = max_calls
        self.min_delay_seconds = min_delay_seconds
        self._sleep = sleep_fn
        self._clock = clock_fn
        self.calls_made = 0
        self._last_call_at: float | None = None

    def before_call(self) -> None:
        if self.calls_made >= self.max_calls:
            raise RuntimeError(
                f"FreeTierGuard call cap reached ({self.calls_made}/{self.max_calls})"
            )
        if self._last_call_at is not None and self.min_delay_seconds > 0:
            elapsed = self._clock() - self._last_call_at
            remaining = self.min_delay_seconds - elapsed
            if remaining > 0:
                self._sleep(remaining)
        self.calls_made += 1
        self._last_call_at = self._clock()


def create_genai_client(config: LabConfig) -> Any:
    """Creates a google-genai client when an API key is configured."""
    if not config.api_key:
        raise RuntimeError("GEMINI_API_KEY is required for --live mode.")
    from google import genai

    return genai.Client(api_key=config.api_key)


def extract_interaction_text(response: Any) -> str:
    """Extracts text from a client.interactions.create response."""
    if response is None:
        return ""
    outputs = getattr(response, "outputs", None)
    if isinstance(outputs, list):
        parts: list[str] = []
        for item in outputs:
            text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
            if isinstance(text, str) and text:
                parts.append(text)
        if parts:
            return "\n".join(parts)
    text = getattr(response, "text", None)
    return text if isinstance(text, str) else ""


def extract_usage(response: Any) -> dict[str, int]:
    """Extracts normalized token usage counts from a response object or dict."""
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return {"input_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "total_tokens": 0}

    def _get(key: str, alt: str | None = None) -> int:
        val = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
        if val is None and alt:
            val = usage.get(alt) if isinstance(usage, dict) else getattr(usage, alt, None)
        return int(val or 0)

    input_tokens = _get("total_input_tokens", "input_tokens")
    output_tokens = _get("total_output_tokens", "output_tokens")
    thought_tokens = _get("total_thought_tokens", "thought_tokens")
    total_tokens = _get("total_tokens") or (input_tokens + output_tokens + thought_tokens)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thought_tokens": thought_tokens,
        "total_tokens": total_tokens,
    }


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Formats headers and rows as a GitHub-flavored Markdown table."""
    head = "| " + " | ".join(str(h) for h in headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([head, sep, *body])
