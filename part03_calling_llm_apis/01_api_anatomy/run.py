from __future__ import annotations

import argparse
from types import SimpleNamespace

from genai_lab.part03 import normalize_interaction_payload
from genai_lab.runtime import FreeTierGuard, LabConfig, create_genai_client, markdown_table

OFFLINE_PAYLOADS = [
    (
        "stateless (store=False)",
        SimpleNamespace(
            id="int_offline_stateless",
            status="completed",
            steps=[SimpleNamespace(text="Synthetic ACK: stateless mode confirmed.")],
            usage={"total_input_tokens": 18, "total_output_tokens": 8, "total_tokens": 26},
        ),
    ),
    (
        "chain turn 1 (store=True)",
        SimpleNamespace(
            id="int_offline_turn1",
            status="completed",
            steps=[SimpleNamespace(text="Remembered synthetic code: ZEBRA-42.")],
            usage={"total_input_tokens": 22, "total_output_tokens": 9, "total_tokens": 31},
        ),
    ),
    (
        "chain turn 2 (prev_id)",
        SimpleNamespace(
            id="int_offline_turn2",
            status="completed",
            steps=[SimpleNamespace(text="The synthetic code from turn 1 is ZEBRA-42.")],
            usage={
                "total_input_tokens": 36,
                "total_cached_tokens": 18,
                "total_output_tokens": 11,
                "total_tokens": 47,
            },
        ),
    ),
]


def run(live: bool) -> None:
    config = LabConfig.from_env()
    guard = FreeTierGuard(max_calls=3, min_delay_seconds=config.min_delay_seconds)
    client = create_genai_client(config) if live else None

    records: list[tuple[str, dict[str, object]]] = []
    if live and client is not None:
        guard.before_call()
        stateless = client.interactions.create(
            model=config.model,
            input="Reply with: stateless mode confirmed.",
            store=False,
            generation_config={"thinking_level": "minimal"},
        )
        records.append(("stateless (store=False)", normalize_interaction_payload(stateless)))

        # store=True is only used here for the synthetic 2-turn chaining check.
        guard.before_call()
        turn1 = client.interactions.create(
            model=config.model,
            input="Remember the synthetic code ZEBRA-42 and reply OK.",
            store=True,
            generation_config={"thinking_level": "minimal"},
        )
        norm1 = normalize_interaction_payload(turn1)
        records.append(("chain turn 1 (store=True)", norm1))

        guard.before_call()
        turn2 = client.interactions.create(
            model=config.model,
            input="What synthetic code did I just ask you to remember?",
            previous_interaction_id=norm1["id"],
            store=True,
            generation_config={"thinking_level": "minimal"},
        )
        records.append(("chain turn 2 (prev_id)", normalize_interaction_payload(turn2)))
    else:
        for label, interaction in OFFLINE_PAYLOADS:
            records.append((label, normalize_interaction_payload(interaction)))

    rows: list[list[object]] = []
    for label, norm in records:
        usage = norm["usage"]
        assert isinstance(usage, dict)
        preview = str(norm["output_text"]).replace("\n", " ")[:40]
        rows.append(
            [
                label,
                str(norm["id"])[:18],
                norm["status"],
                norm["step_count"],
                usage["input"],
                usage["cached"],
                usage["output"],
                usage["total"],
                preview,
            ]
        )

    print(
        markdown_table(
            ["Mode", "ID", "Status", "Steps", "In", "Cached", "Out", "Total", "Preview"],
            rows,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3.1: Interactions API anatomy & chaining.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API (max 3 calls).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
