from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterable
from typing import Any


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_step_text(step: Any) -> str:
    text = _get(step, "text")
    if isinstance(text, str) and text:
        return text
    delta = _get(step, "delta")
    delta_text = _get(delta, "text")
    if isinstance(delta_text, str) and delta_text:
        return delta_text
    content = _get(step, "content")
    if isinstance(content, str) and content:
        return content
    if isinstance(content, list):
        parts = [_get(part, "text", "") for part in content]
        joined = "".join(p for p in parts if isinstance(p, str))
        if joined:
            return joined
    return ""


def normalize_interaction_payload(interaction: Any) -> dict[str, Any]:
    """Normalizes a client.interactions.create response using .steps and usage."""
    steps = _get(interaction, "steps") or []
    if not isinstance(steps, list):
        steps = list(steps)

    texts = [_extract_step_text(step) for step in steps]
    output_text = "\n".join(t for t in texts if t)
    if not output_text:
        fallback = _get(interaction, "text", "")
        output_text = fallback if isinstance(fallback, str) else ""

    usage = _get(interaction, "usage")
    inp = int(_get(usage, "total_input_tokens") or 0)
    cached = int(_get(usage, "total_cached_tokens") or 0)
    out = int(_get(usage, "total_output_tokens") or 0)
    thought = int(_get(usage, "total_thought_tokens") or 0)
    total = int(_get(usage, "total_tokens") or 0) or (inp + out + thought)

    return {
        "id": _get(interaction, "id", ""),
        "status": _get(interaction, "status", "unknown"),
        "step_count": len(steps),
        "output_text": output_text,
        "usage": {
            "input": inp,
            "cached": cached,
            "output": out,
            "thought": thought,
            "total": total,
        },
    }


def assemble_stream_events(events: Iterable[Any]) -> dict[str, Any]:
    """Collects streamed step.delta text chunks and terminal status."""
    chunks: list[str] = []
    ttft_ms: float | None = None
    total_ms = 0.0
    incomplete = False

    for event in events:
        event_type = _get(event, "event_type") or _get(event, "type") or ""
        elapsed = _get(event, "elapsed_ms")
        if elapsed is not None:
            total_ms = float(elapsed)

        if event_type == "step.delta":
            delta = _get(event, "delta")
            chunk = _get(delta, "text")
            if not isinstance(chunk, str):
                chunk = _get(event, "text", "")
            if isinstance(chunk, str) and chunk:
                if ttft_ms is None:
                    ttft_ms = float(elapsed) if elapsed is not None else 0.0
                chunks.append(chunk)

        nested_interaction = _get(event, "interaction")
        status = _get(event, "status") or _get(nested_interaction, "status")
        if status == "incomplete" or event_type == "interaction.incomplete":
            incomplete = True

    return {
        "full_text": "".join(chunks),
        "chunk_count": len(chunks),
        "ttft_ms": round(ttft_ms if ttft_ms is not None else 0.0, 2),
        "total_ms": round(total_ms, 2),
        "incomplete": incomplete,
    }


class TransientAPIError(Exception):
    """Retryable or non-retryable HTTP/API error carrying status_code."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def retry_with_backoff(
    fn: Callable[[], Any],
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 16.0,
    jitter: float = 0.25,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
) -> tuple[Any, list[dict[str, Any]]]:
    """Retries TransientAPIError (429/503) and TimeoutError with exponential backoff."""
    attempts_log: list[dict[str, Any]] = []
    for attempt in range(max_retries + 1):
        try:
            result = fn()
            attempts_log.append({"attempt": attempt + 1, "status": "ok", "delay": 0.0})
            return result, attempts_log
        except (TransientAPIError, TimeoutError) as exc:
            if isinstance(exc, TransientAPIError) and exc.status_code not in (429, 503):
                attempts_log.append(
                    {"attempt": attempt + 1, "status": f"fail_fast({exc.status_code})", "delay": 0.0}
                )
                raise
            if attempt >= max_retries:
                attempts_log.append({"attempt": attempt + 1, "status": "exhausted", "delay": 0.0})
                raise
            raw = min(max_delay, base_delay * (2**attempt))
            delay = round(raw + raw * jitter * rng(), 4)
            attempts_log.append(
                {
                    "attempt": attempt + 1,
                    "status": f"retry({getattr(exc, 'status_code', 'timeout')})",
                    "delay": delay,
                }
            )
            sleep_fn(delay)
    raise RuntimeError("Unreachable retry loop exit")


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    thought_tokens: int = 0,
    cached_tokens: int = 0,
    price_input_per_1m: float = 0.30,
    price_output_per_1m: float = 2.50,
    price_cached_per_1m: float = 0.03,
) -> float:
    """Estimates USD cost with cached input discount and thinking billed at output rate."""
    billable_input = max(0, input_tokens - cached_tokens)
    input_cost = (billable_input / 1_000_000) * price_input_per_1m
    cached_cost = (cached_tokens / 1_000_000) * price_cached_per_1m
    output_cost = ((output_tokens + thought_tokens) / 1_000_000) * price_output_per_1m
    return round(input_cost + cached_cost + output_cost, 6)
