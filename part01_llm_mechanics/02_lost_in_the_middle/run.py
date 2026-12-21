from __future__ import annotations

import argparse

from genai_lab.part01 import aggregate_position_accuracy, build_haystack, score_retrieval
from genai_lab.runtime import (
    FreeTierGuard,
    LabConfig,
    create_genai_client,
    extract_interaction_text,
    markdown_table,
)

POSITIONS = (0, 25, 50, 75, 100)


def _offline_simulate(haystack: str, position_pct: int, trial: int, needle: str) -> str:
    # Deterministic U-shaped recall curve: edges (0%, 100%) hold up better than middle (50%).
    if position_pct in (0, 100):
        return f"Found value: {needle}"
    if position_pct in (25, 75) and trial % 2 == 0:
        return f"Found value: {needle}"
    if position_pct == 50 and trial == 0:
        return "Value not found in archive."
    return f"Found value: {needle}" if len(haystack) > 0 and trial % 3 == 1 else "Not sure."


def run(live: bool, trials: int) -> None:
    config = LabConfig.from_env()
    guard = FreeTierGuard(max_calls=5 * trials, min_delay_seconds=config.min_delay_seconds)
    client = create_genai_client(config) if live else None

    records: list[tuple[int, bool]] = []
    for trial in range(trials):
        secret = f"ALPHA-{700 + trial}"
        needle = f"CRITICAL_KEY={secret}"
        for pos in POSITIONS:
            haystack = build_haystack(needle, position_pct=pos, num_distractors=24, seed=42 + trial)
            if live and client is not None:
                guard.before_call()
                prompt = (
                    "Read the records below and reply ONLY with the exact CRITICAL_KEY value.\n\n"
                    f"{haystack}"
                )
                resp = client.interactions.create(model=config.model, input=prompt, store=False)
                answer = extract_interaction_text(resp)
            else:
                answer = _offline_simulate(haystack, pos, trial, secret)
            records.append((pos, score_retrieval(answer, secret)))

    summary = aggregate_position_accuracy(records)
    rows = [[f"{pos}%", trials, f"{acc:.1%}"] for pos, acc in summary.items()]
    print(markdown_table(["Needle Position", "Trials", "Accuracy"], rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 02: Lost in the middle retrieval test.")
    parser.add_argument("--trials", type=int, default=2, help="Trials per position.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API (max 5*trials).")
    args = parser.parse_args()
    run(live=args.live, trials=max(1, args.trials))


if __name__ == "__main__":
    main()
