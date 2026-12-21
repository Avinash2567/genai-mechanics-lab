from __future__ import annotations

import argparse

from genai_lab.part01 import estimate_tokens_offline, parse_json_safely, token_metrics
from genai_lab.runtime import (
    FreeTierGuard,
    LabConfig,
    create_genai_client,
    extract_interaction_text,
    markdown_table,
)

SAMPLES: dict[str, str] = {
    "English": (
        "Large language models predict the next token using context windows, "
        "which makes concise prompts cheaper and faster to process."
    ),
    "JSON": '{"service":"checkout","status":"ok","retries":2,"latency_ms":41.5,"region":"us-east"}',
    "Java": (
        "public class Budget { public static int clamp(int n, int max) { "
        "return Math.min(n, max); } }"
    ),
}

TRUNCATED_JSON = '{"service": "checkout", "status": "ok", "items": [{"id": 1'
INCOMPLETE_STATUS_JSON = '{"service": "checkout", "status": "incomplete", "items": []}'


def run(live: bool) -> None:
    config = LabConfig.from_env()
    guard = FreeTierGuard(max_calls=4, min_delay_seconds=config.min_delay_seconds)
    client = create_genai_client(config) if live else None

    rows: list[list[object]] = []
    for label, text in SAMPLES.items():
        if live and client is not None:
            guard.before_call()
            counted = client.models.count_tokens(model=config.model, contents=text)
            tokens = int(getattr(counted, "total_tokens", 0))
            source = "live"
        else:
            tokens = estimate_tokens_offline(text)
            source = "offline"
        m = token_metrics(text, tokens)
        rows.append([label, source, m["chars"], m["words"], m["tokens"], m["chars_per_token"]])

    print(
        markdown_table(
            ["Format", "Mode", "Chars", "Words", "Tokens", "Chars/Token"],
            rows,
        )
    )

    if live and client is not None:
        guard.before_call()
        resp = client.interactions.create(
            model=config.model,
            input='Return JSON: {"service":"checkout","status":"ok","items":[1,2,3]}',
            store=False,
            generation_config={"max_output_tokens": 12},
        )
        raw_cutoff = extract_interaction_text(resp) or TRUNCATED_JSON
    else:
        raw_cutoff = TRUNCATED_JSON

    cutoff_check = parse_json_safely(raw_cutoff)
    incomplete_check = parse_json_safely(INCOMPLETE_STATUS_JSON)
    print("\nCutoff checks:")
    print(
        markdown_table(
            ["Case", "OK", "Status", "Error"],
            [
                ["mid-JSON cutoff", cutoff_check["ok"], cutoff_check["status"], cutoff_check["error"]],
                [
                    "status==incomplete",
                    incomplete_check["ok"],
                    incomplete_check["status"],
                    incomplete_check["error"],
                ],
            ],
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 01: Token budget & mid-JSON cutoff check.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API (max 4 calls).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
