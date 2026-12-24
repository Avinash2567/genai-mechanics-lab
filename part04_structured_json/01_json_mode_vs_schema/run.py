from __future__ import annotations

import argparse

from genai_lab.part04 import FlatTicket, diff_schema_conformance, extract_steps_text, sanitize_schema
from genai_lab.runtime import FreeTierGuard, LabConfig, create_genai_client, markdown_table

TICKETS = [
    "Checkout API returned 502 for 40% of EU users; assign to @maya, critical.",
    "Dark mode toggle overlaps footer on Safari; low priority, no assignee yet.",
    "Duplicate webhook events fired on retry; medium priority, assign to @liam.",
]

REQUIRED_KEYS = ("ticket_id", "title", "severity", "assignee")
EXPECTED_TYPES: dict[str, type | tuple[type, ...]] = {
    "ticket_id": str,
    "title": str,
    "severity": str,
    "assignee": (str, type(None)),
}

OFFLINE_OUTPUTS: dict[str, list[str]] = {
    "prompt_only": [
        'Sure! Here is the JSON:\n{"ticket_id": "TCK-1", "title": "EU 502", "severity": "critical"}',
        '{"ticket_id": 102, "title": "Footer overlap", "severity": "low", "assignee": null}',
        '{"ticket_id": "TCK-3", "title": "Dup webhook", "severity": "medium", "extra": true}',
    ],
    "json_mode": [
        '{"ticket_id": "TCK-1", "title": "EU 502", "severity": "critical", "assignee": "@maya"}',
        '{"ticket_id": "TCK-2", "title": "Footer overlap", "severity": "low", "assignee": null}',
        '{"ticket_id": "TCK-3", "title": "Dup webhook", "severity": "medium", "notes": "retry"}',
    ],
    "strict_schema": [
        '{"ticket_id": "TCK-1", "title": "EU 502", "severity": "critical", "assignee": "@maya"}',
        '{"ticket_id": "TCK-2", "title": "Footer overlap", "severity": "low", "assignee": null}',
        '{"ticket_id": "TCK-3", "title": "Dup webhook", "severity": "medium", "assignee": "@liam"}',
    ],
}


def run(live: bool) -> None:
    config = LabConfig.from_env()
    guard = FreeTierGuard(max_calls=9, min_delay_seconds=config.min_delay_seconds)
    client = create_genai_client(config) if live else None

    clean_schema, _ = sanitize_schema(FlatTicket.model_json_schema(), ("minLength", "maxLength"))
    modes: list[tuple[str, dict[str, object] | None]] = [
        ("prompt_only", None),
        ("json_mode", {"mime_type": "application/json"}),
        ("strict_schema", {"mime_type": "application/json", "schema": clean_schema}),
    ]

    rows: list[list[object]] = []
    for mode, response_format in modes:
        valid_count = 0
        schema_count = 0
        drifts: list[str] = []

        for idx, ticket in enumerate(TICKETS):
            if live and client is not None:
                guard.before_call()
                kwargs: dict[str, object] = {
                    "model": config.model,
                    "input": f"Extract ticket JSON (ticket_id, title, severity, assignee): {ticket}",
                    "store": False,
                    "generation_config": {"thinking_level": "minimal"},
                }
                if response_format is not None:
                    kwargs["response_format"] = response_format
                resp = client.interactions.create(**kwargs)
                raw = extract_steps_text(resp)
            else:
                raw = OFFLINE_OUTPUTS[mode][idx]

            diff = diff_schema_conformance(raw, REQUIRED_KEYS, EXPECTED_TYPES)
            valid_count += int(diff["valid_json"])
            schema_count += int(diff["schema_ok"])
            if not diff["schema_ok"]:
                parts = diff["missing"] + diff["extra"] + diff["type_errors"]
                drifts.append(", ".join(parts) or "invalid_json")

        n = len(TICKETS)
        rows.append(
            [
                mode,
                n,
                f"{valid_count}/{n} ({valid_count / n:.0%})",
                f"{schema_count}/{n} ({schema_count / n:.0%})",
                " | ".join(drifts) if drifts else "none",
            ]
        )

    print(markdown_table(["Mode", "Trials", "Valid JSON", "Schema OK", "Drift Details"], rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 4.1: Prompt-only vs JSON mode vs Schema.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API (max 9 calls).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
