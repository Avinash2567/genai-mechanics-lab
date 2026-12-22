from __future__ import annotations

import argparse

from genai_lab.part01 import estimate_tokens_offline
from genai_lab.part02 import build_few_shot_prompt, score_classification
from genai_lab.runtime import (
    FreeTierGuard,
    LabConfig,
    create_genai_client,
    extract_interaction_text,
    markdown_table,
)

EXAMPLES = [
    ("Oh great, another 502 error on login—just what I needed.", "BUG"),
    ("Charged twice on invoice #99, also dark mode is broken.", "BILLING"),
    ("All regions returning timeouts for every customer since 14:02 UTC.", "OUTAGE"),
]

TEST_CASES = [
    ("sarcasm", "Love how clicking Save wipes my entire form, brilliant UX!", "BUG"),
    ("mixed", "My card was billed twice; also please add CSV export.", "BILLING"),
    ("implicit_outage", "Zero requests have succeeded across us-east or eu-west for 10m.", "OUTAGE"),
]

OFFLINE_PREDS: dict[int, list[str]] = {
    0: ["FEATURE", "FEATURE", "BUG"],
    1: ["BUG", "FEATURE", "OUTAGE"],
    3: ["BUG", "BILLING", "OUTAGE"],
}


def run(live: bool) -> None:
    config = LabConfig.from_env()
    guard = FreeTierGuard(max_calls=9, min_delay_seconds=config.min_delay_seconds)
    client = create_genai_client(config) if live else None

    labels = [label for _, _, label in TEST_CASES]
    baseline_tokens: int | None = None
    rows: list[list[object]] = []

    for k in (0, 1, 3):
        prompts = [build_few_shot_prompt(EXAMPLES, ticket, k=k) for _, ticket, _ in TEST_CASES]
        avg_tokens = round(sum(estimate_tokens_offline(p) for p in prompts) / len(prompts))
        if baseline_tokens is None:
            baseline_tokens = avg_tokens
        token_delta = avg_tokens - baseline_tokens

        if live and client is not None:
            preds: list[str] = []
            for prompt in prompts:
                guard.before_call()
                resp = client.interactions.create(
                    model=config.model,
                    input=prompt,
                    system_instruction="Output only one category label.",
                    store=False,
                    generation_config={"thinking_level": "minimal"},
                )
                preds.append(extract_interaction_text(resp))
        else:
            preds = OFFLINE_PREDS[k]

        scored = score_classification(preds, labels)
        rows.append(
            [
                f"{k}-shot",
                f"{scored['correct']}/{scored['total']}",
                f"{scored['accuracy']}%",
                avg_tokens,
                f"+{token_delta}",
            ]
        )

    print(markdown_table(["Setting", "Correct", "Accuracy", "Avg Prompt Tokens", "Delta"], rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2.2: Few-shot eval & token cost delta.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API (max 9 calls).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
