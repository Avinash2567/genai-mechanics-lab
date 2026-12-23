from __future__ import annotations

import argparse
import random

from genai_lab.part03 import (
    TransientAPIError,
    estimate_cost_usd,
    normalize_interaction_payload,
    retry_with_backoff,
)
from genai_lab.runtime import FreeTierGuard, LabConfig, create_genai_client, markdown_table


def _run_retry_simulations() -> list[list[object]]:
    rng = random.Random(42).random
    noop_sleep = lambda _s: None  # noqa: E731

    seq = iter(
        [
            TransientAPIError("Rate limited", 429),
            TransientAPIError("Service unavailable", 503),
            "200 OK",
        ]
    )

    def flaky_call() -> str:
        item = next(seq)
        if isinstance(item, Exception):
            raise item
        return item

    res, transient_log = retry_with_backoff(flaky_call, sleep_fn=noop_sleep, rng=rng)

    def bad_request() -> str:
        raise TransientAPIError("Bad request", 400)

    try:
        retry_with_backoff(bad_request, sleep_fn=noop_sleep, rng=rng)
        fail_log: list[dict[str, object]] = []
    except TransientAPIError as exc:
        fail_log = [{"attempt": 1, "status": f"fail_fast({exc.status_code})", "delay": 0.0}]

    rows: list[list[object]] = []
    for entry in transient_log:
        rows.append(["429 -> 503 -> 200", entry["attempt"], entry["status"], entry["delay"], res])
    for entry in fail_log:
        rows.append(["400 fail-fast", entry["attempt"], entry["status"], entry["delay"], "raised"])
    return rows


def run(live: bool) -> None:
    print("Retry & Backoff Simulation (offline, no sleep):")
    print(
        markdown_table(
            ["Scenario", "Attempt", "Status", "Delay (s)", "Result"],
            _run_retry_simulations(),
        )
    )

    cost_cases = [
        ("normal", 10_000, 1_000, 0, 0),
        ("cached (80%)", 10_000, 1_000, 0, 8_000),
        ("thinking-heavy", 10_000, 1_000, 4_000, 0),
    ]
    cost_rows = [
        [
            name,
            inp,
            cached,
            out,
            thought,
            f"${estimate_cost_usd(inp, out, thought_tokens=thought, cached_tokens=cached):.6f}",
        ]
        for name, inp, out, thought, cached in cost_cases
    ]

    if live:
        config = LabConfig.from_env()
        guard = FreeTierGuard(max_calls=1, min_delay_seconds=config.min_delay_seconds)
        client = create_genai_client(config)
        guard.before_call()
        resp = client.interactions.create(
            model=config.model,
            input="Reply with OK.",
            store=False,
            generation_config={"thinking_level": "minimal"},
        )
        usage = normalize_interaction_payload(resp)["usage"]
        live_cost = estimate_cost_usd(
            usage["input"],
            usage["output"],
            thought_tokens=usage["thought"],
            cached_tokens=usage["cached"],
        )
        cost_rows.append(
            [
                "live call",
                usage["input"],
                usage["cached"],
                usage["output"],
                usage["thought"],
                f"${live_cost:.6f}",
            ]
        )

    print("\nEstimated USD Cost (gemini-3.5-flash-lite: $0.30/1M in, $0.03/1M cached, $2.50/1M out):")
    print(markdown_table(["Profile", "Input", "Cached", "Output", "Thought", "Cost (USD)"], cost_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3.3: Retry backoff & USD cost estimator.")
    parser.add_argument("--live", action="store_true", help="Log 1 live call cost (max 1 call).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
