from __future__ import annotations

from types import SimpleNamespace

import pytest

from genai_lab.part03 import (
    TransientAPIError,
    assemble_stream_events,
    estimate_cost_usd,
    normalize_interaction_payload,
    retry_with_backoff,
)


def test_normalize_interaction_payload_without_cached_field() -> None:
    interaction = SimpleNamespace(
        id="int_123",
        status="completed",
        steps=[SimpleNamespace(text="Hello "), SimpleNamespace(text="world")],
        usage={"total_input_tokens": 10, "total_output_tokens": 4, "total_thought_tokens": 2},
    )
    norm = normalize_interaction_payload(interaction)
    assert norm["id"] == "int_123"
    assert norm["status"] == "completed"
    assert norm["step_count"] == 2
    assert norm["output_text"] == "Hello \nworld"
    assert norm["usage"] == {"input": 10, "cached": 0, "output": 4, "thought": 2, "total": 16}


def test_assemble_stream_events_and_incomplete() -> None:
    events = [
        {"event_type": "step.delta", "delta": {"text": '{"ok": '}, "elapsed_ms": 50.0},
        {"event_type": "step.delta", "delta": {"text": "tru"}, "elapsed_ms": 120.0},
        {"event_type": "interaction.incomplete", "status": "incomplete", "elapsed_ms": 130.0},
    ]
    res = assemble_stream_events(events)
    assert res == {
        "full_text": '{"ok": tru',
        "chunk_count": 2,
        "ttft_ms": 50.0,
        "total_ms": 130.0,
        "incomplete": True,
    }


def test_retry_with_backoff_transient_and_fail_fast() -> None:
    sleeps: list[float] = []
    outcomes = iter(
        [
            TransientAPIError("429", 429),
            TransientAPIError("503", 503),
            "success",
        ]
    )

    def flaky() -> str:
        val = next(outcomes)
        if isinstance(val, Exception):
            raise val
        return val

    res, log = retry_with_backoff(
        flaky,
        max_retries=3,
        base_delay=1.0,
        jitter=0.0,
        sleep_fn=sleeps.append,
        rng=lambda: 0.0,
    )
    assert res == "success"
    assert sleeps == [1.0, 2.0]
    assert len(log) == 3

    def client_err() -> str:
        raise TransientAPIError("400", 400)

    with pytest.raises(TransientAPIError):
        retry_with_backoff(client_err, sleep_fn=sleeps.append, rng=lambda: 0.0)


def test_estimate_cost_usd_cached_and_thinking() -> None:
    # billable_input = 10_000 - 8_000 = 2_000 -> $0.0006
    # cached = 8_000 -> $0.00024
    # output + thought = 1_000 + 3_000 = 4_000 -> $0.0100
    cost = estimate_cost_usd(
        input_tokens=10_000,
        output_tokens=1_000,
        thought_tokens=3_000,
        cached_tokens=8_000,
    )
    assert cost == pytest.approx(0.01084)
