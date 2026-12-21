from __future__ import annotations

import argparse

from genai_lab.part01 import simulate_json_sampling
from genai_lab.runtime import (
    FreeTierGuard,
    LabConfig,
    create_genai_client,
    extract_interaction_text,
    extract_usage,
    markdown_table,
)

# Synthetic 3-step JSON generation: step 0="{", step 1='"ok":true', step 2="}" vs malformed tokens.
LOGITS_BY_STEP = [
    [6.0, 1.0, 0.2],
    [5.5, 2.2, 1.5],
    [6.0, 1.8, 0.4],
]
VOCAB_BY_STEP = [
    ["{", "[", " "],
    ['"ok":true', '"ok":', "ok:true"],
    ["}", "", "]"],
]
MATRIX = [(0.2, 0.9), (0.7, 0.9), (1.2, 0.95), (1.5, 1.0)]


def run(live: bool) -> None:
    rows: list[list[object]] = []
    for temp, top_p in MATRIX:
        res = simulate_json_sampling(
            LOGITS_BY_STEP, VOCAB_BY_STEP, temperature=temp, top_p=top_p, trials=40, seed=42
        )
        rows.append([temp, top_p, res["valid_count"], res["trials"], f"{res['valid_rate']:.1%}"])

    print("Local softmax + top-p JSON validity matrix (temp/top_p are ignored on Gemini 3.5+):")
    print(markdown_table(["Temp", "Top-p", "Valid", "Trials", "Valid Rate"], rows))

    if live:
        config = LabConfig.from_env()
        guard = FreeTierGuard(max_calls=2, min_delay_seconds=config.min_delay_seconds)
        client = create_genai_client(config)
        live_rows: list[list[object]] = []
        for level in ("minimal", "low"):
            guard.before_call()
            resp = client.interactions.create(
                model=config.model,
                input='Return valid JSON only: {"status":"ok","value":42}',
                store=False,
                generation_config={"thinking_level": level},
            )
            usage = extract_usage(resp)
            text = extract_interaction_text(resp).replace("\n", " ")[:48]
            live_rows.append([level, usage["thought_tokens"], usage["output_tokens"], text])
        print("\nLive Gemini 3.5+ thinking_level comparison:")
        print(markdown_table(["thinking_level", "Thought Tokens", "Output Tokens", "Preview"], live_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 03: Local sampling matrix & thinking_level.")
    parser.add_argument(
        "--live", action="store_true", help="Compare thinking_level minimal vs low (max 2 calls)."
    )
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
