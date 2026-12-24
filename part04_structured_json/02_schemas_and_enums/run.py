from __future__ import annotations

import argparse

from genai_lab.part04 import (
    FlatTicket,
    NestedTicketReport,
    ValidatedTicket,
    extract_steps_text,
    sanitize_schema,
    schema_complexity_stats,
)
from genai_lab.runtime import (
    FreeTierGuard,
    LabConfig,
    create_genai_client,
    extract_usage,
    markdown_table,
)

DROP_KEYS = ("minLength", "maxLength")


def run(live: bool) -> None:
    config = LabConfig.from_env()
    guard = FreeTierGuard(max_calls=2, min_delay_seconds=config.min_delay_seconds)
    client = create_genai_client(config) if live else None

    models = [
        ("FlatTicket", FlatTicket),
        ("NestedTicketReport", NestedTicketReport),
        ("ValidatedTicket", ValidatedTicket),
    ]

    rows: list[list[object]] = []
    for name, model_cls in models:
        raw_schema = model_cls.model_json_schema()
        cleaned_schema, removed = sanitize_schema(raw_schema, DROP_KEYS)
        stats = schema_complexity_stats(cleaned_schema)

        note = f"{len(removed)} stripped"
        if live and client is not None and name in ("FlatTicket", "NestedTicketReport"):
            guard.before_call()
            resp = client.interactions.create(
                model=config.model,
                input=f"Return a valid synthetic {name} JSON example.",
                store=False,
                response_format={"mime_type": "application/json", "schema": cleaned_schema},
                generation_config={"thinking_level": "minimal"},
            )
            usage = extract_usage(resp)
            text_len = len(extract_steps_text(resp))
            note = f"{len(removed)} stripped; live out={usage['output_tokens']}t ({text_len}c)"

        rows.append(
            [
                name,
                stats["max_depth"],
                stats["properties"],
                stats["enums"],
                stats["nullable_fields"],
                note,
            ]
        )

    print(
        markdown_table(
            ["Model", "Max Depth", "Properties", "Enums", "Nullable", "Sanitization"],
            rows,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 4.2: Schema complexity & sanitization.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API (max 2 calls).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
