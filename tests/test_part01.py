from __future__ import annotations

from types import SimpleNamespace

import pytest

from genai_lab.part01 import (
    aggregate_position_accuracy,
    apply_top_p,
    build_haystack,
    classify_guard_outcome,
    estimate_tokens_offline,
    parse_json_safely,
    score_retrieval,
    simulate_json_sampling,
    softmax_temperature,
    token_metrics,
    verify_citations,
)
from genai_lab.runtime import FreeTierGuard, LabConfig, extract_usage, markdown_table


def test_free_tier_guard_cap_and_delay_without_sleeping() -> None:
    now = [10.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    guard = FreeTierGuard(max_calls=2, min_delay_seconds=4.5, sleep_fn=fake_sleep, clock_fn=fake_clock)
    guard.before_call()
    now[0] += 1.0
    guard.before_call()

    assert sleeps == [pytest.approx(3.5)]
    assert guard.calls_made == 2
    with pytest.raises(RuntimeError, match="cap reached"):
        guard.before_call()


def test_runtime_helpers() -> None:
    cfg = LabConfig(api_key="", model="gemini-3.5-flash-lite", min_delay_seconds=4.5)
    assert cfg.model == "gemini-3.5-flash-lite"

    resp = SimpleNamespace(usage={"total_input_tokens": 12, "total_output_tokens": 5})
    usage = extract_usage(resp)
    assert usage == {"input_tokens": 12, "output_tokens": 5, "thought_tokens": 0, "total_tokens": 17}

    table = markdown_table(["A", "B"], [[1, 2]])
    assert "| A | B |" in table
    assert "| 1 | 2 |" in table


def test_token_helpers_and_json_parser() -> None:
    assert estimate_tokens_offline("") == 0
    tokens = estimate_tokens_offline('{"k": 1, "v": "ok"}')
    assert tokens > 0
    metrics = token_metrics("hello world", 3)
    assert metrics["words"] == 2
    assert metrics["tokens"] == 3

    assert parse_json_safely('{"status":"ok"}')["ok"] is True
    incomplete = parse_json_safely('{"status":"incomplete"}')
    assert incomplete["ok"] is False
    assert incomplete["status"] == "incomplete"
    broken = parse_json_safely('{"status": "ok"')
    assert broken["ok"] is False
    assert broken["status"] == "incomplete"


def test_haystack_and_retrieval_aggregation() -> None:
    haystack = build_haystack("CRITICAL_KEY=X1", position_pct=50, num_distractors=10, seed=1)
    lines = haystack.splitlines()
    assert len(lines) == 11
    assert lines[5] == "CRITICAL_KEY=X1"
    assert score_retrieval("Answer: critical_key=x1", "CRITICAL_KEY=X1") is True

    agg = aggregate_position_accuracy([(0, True), (0, False), (100, True)])
    assert agg == {0: 0.5, 100: 1.0}


def test_sampling_math_and_simulator() -> None:
    probs = softmax_temperature([2.0, 1.0, 0.0], temperature=0.5)
    assert sum(probs) == pytest.approx(1.0)
    assert probs[0] > probs[1] > probs[2]

    filtered = apply_top_p([0.7, 0.2, 0.1], top_p=0.8)
    assert filtered[2] == 0.0
    assert sum(filtered) == pytest.approx(1.0)

    sim = simulate_json_sampling(
        [[5.0, 0.1], [5.0, 0.1], [5.0, 0.1]],
        [["{", "["], ['"a":1', "a:1"], ["}", ""]],
        temperature=0.2,
        top_p=0.9,
        trials=20,
        seed=7,
    )
    assert sim["trials"] == 20
    assert sim["valid_rate"] >= 0.9


def test_citations_and_guard_classification() -> None:
    res = verify_citations("Limit is 100 [doc:D1] and [doc:D99].", {"D1", "D2"})
    assert res["valid_ids"] == ["D1"]
    assert res["invalid_ids"] == ["D99"]
    assert res["all_valid"] is False

    assert classify_guard_outcome("100 rpm [doc:D1]", {"D1"}, answerable=True) == "grounded_answer"
    assert classify_guard_outcome("100 rpm", {"D1"}, answerable=True) == "ungrounded_answer"
    assert (
        classify_guard_outcome("Insufficient information.", {"D1"}, answerable=False)
        == "correct_refusal"
    )
    assert (
        classify_guard_outcome("99.9% SLA [doc:D9]", {"D1"}, answerable=False)
        == "hallucinated_citation"
    )
