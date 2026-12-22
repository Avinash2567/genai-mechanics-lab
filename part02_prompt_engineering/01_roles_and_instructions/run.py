from __future__ import annotations

import argparse

from genai_lab.part01 import estimate_tokens_offline
from genai_lab.part02 import score_rubric
from genai_lab.runtime import (
    FreeTierGuard,
    LabConfig,
    create_genai_client,
    extract_interaction_text,
    extract_usage,
    markdown_table,
)

MAX_WORDS = 45
REQUIRED_LABELS = ("Impact:", "Action:")
FORBIDDEN_PHRASES = ("as an ai", "maybe", "sorry")

RAW_PROMPT = "Tell the team about the checkout latency spike."
STRUCTURED_SYSTEM = (
    "You are an incident commander. Output two lines labeled 'Impact:' and 'Action:'. "
    f"Stay under {MAX_WORDS} words. Never apologize or hedge."
)
STRUCTURED_PROMPT = (
    "Checkout p99 latency jumped from 180ms to 2400ms after deploy v42. Summarize for on-call."
)

OFFLINE_REPLIES = {
    "raw": (
        "Sorry, as an AI I cannot see your metrics, but maybe the checkout service is slow "
        "because of a database lock or network issue. You could check logs or restart pods."
    ),
    "structured": (
        "Impact: Checkout p99 latency rose from 180ms to 2400ms following deploy v42.\n"
        "Action: Roll back v42 immediately and verify p99 recovery."
    ),
}


def run(live: bool) -> None:
    config = LabConfig.from_env()
    guard = FreeTierGuard(max_calls=2, min_delay_seconds=config.min_delay_seconds)
    client = create_genai_client(config) if live else None

    modes = [
        ("raw", None, RAW_PROMPT),
        ("structured", STRUCTURED_SYSTEM, STRUCTURED_PROMPT),
    ]

    rows: list[list[object]] = []
    for mode, sys_inst, prompt in modes:
        if live and client is not None:
            guard.before_call()
            kwargs: dict[str, object] = {
                "model": config.model,
                "input": prompt,
                "store": False,
                "generation_config": {"thinking_level": "minimal"},
            }
            if sys_inst is not None:
                kwargs["system_instruction"] = sys_inst
            resp = client.interactions.create(**kwargs)
            reply = extract_interaction_text(resp)
            tokens = extract_usage(resp)["output_tokens"] or estimate_tokens_offline(reply)
        else:
            reply = OFFLINE_REPLIES[mode]
            tokens = estimate_tokens_offline(reply)

        res = score_rubric(reply, MAX_WORDS, REQUIRED_LABELS, FORBIDDEN_PHRASES)
        rows.append(
            [
                mode,
                res["within_word_limit"],
                res["has_required_labels"],
                res["no_forbidden_phrases"],
                f"{res['score']}/{res['max_score']}",
                tokens,
            ]
        )

    print(
        markdown_table(
            ["Mode", "Words<=45", "Labels", "No Forbidden", "Score", "Out Tokens"],
            rows,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2.1: Roles, instructions, and rubric check.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API (max 2 calls).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
