from __future__ import annotations

import argparse

from genai_lab.part04 import (
    ValidatedTicket,
    extract_steps_text,
    sanitize_schema,
    validate_and_repair,
)
from genai_lab.runtime import FreeTierGuard, LabConfig, create_genai_client, markdown_table


def _offline_repair_scenario(attempt: int, feedback: str | None) -> str:
    if attempt == 1:
        return '{"ticket_id": "T1", "title": "Fix checkout", "severity": "high"}'
    assert feedback is not None
    return '{"ticket_id": "TCK-1042", "title": "Fix checkout latency", "severity": "high"}'


def _offline_exhaust_scenario(attempt: int, _feedback: str | None) -> str:
    return f'{{"ticket_id": "X{attempt}", "title": "Bad", "severity": "unknown"}}'


def run(live: bool) -> None:
    rows: list[list[object]] = []

    if live:
        config = LabConfig.from_env()
        guard = FreeTierGuard(max_calls=3, min_delay_seconds=config.min_delay_seconds)
        client = create_genai_client(config)
        clean_schema, _ = sanitize_schema(
            ValidatedTicket.model_json_schema(), ("minLength", "maxLength")
        )

        def live_call(attempt: int, feedback: str | None) -> str:
            guard.before_call()
            prompt = "Create a ValidatedTicket JSON for a checkout timeout bug."
            if feedback:
                prompt += f"\nPrevious output failed validation: {feedback}. Fix and return JSON."
            resp = client.interactions.create(
                model=config.model,
                input=prompt,
                store=False,
                response_format={"mime_type": "application/json", "schema": clean_schema},
                generation_config={"thinking_level": "minimal"},
            )
            return extract_steps_text(resp)

        parsed, log = validate_and_repair(live_call, ValidatedTicket, max_retries=2)
        status = "parsed" if parsed else "exhausted"
        for entry in log:
            rows.append(["live_repair", entry["attempt"], entry["ok"], entry["error"] or "-", status])
    else:
        scenarios = [
            ("repaired_on_retry", _offline_repair_scenario),
            ("exhausted_retries", _offline_exhaust_scenario),
        ]
        for name, fn in scenarios:
            parsed, log = validate_and_repair(fn, ValidatedTicket, max_retries=2)
            status = "parsed" if parsed else "exhausted"
            for entry in log:
                rows.append([name, entry["attempt"], entry["ok"], entry["error"] or "-", status])

    print(markdown_table(["Scenario", "Attempt", "OK", "Validation Error", "Final"], rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 4.3: App-side Pydantic validation & repair.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API (max 3 calls).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
