from __future__ import annotations

import argparse
import time
from types import SimpleNamespace

from genai_lab.part03 import assemble_stream_events, normalize_interaction_payload
from genai_lab.runtime import FreeTierGuard, LabConfig, create_genai_client, markdown_table

PROMPT = "List three benefits of HTTP streaming in one short sentence."

OFFLINE_STREAM_EVENTS = [
    {"event_type": "step.delta", "delta": {"text": "Streaming lowers "}, "elapsed_ms": 115.0},
    {"event_type": "step.delta", "delta": {"text": "TTFT, improves "}, "elapsed_ms": 210.0},
    {"event_type": "step.delta", "delta": {"text": "UX, and enables early cancel."}, "elapsed_ms": 340.0},
    {"event_type": "interaction.complete", "status": "completed", "elapsed_ms": 345.0},
]

OFFLINE_SYNC_INTERACTION = SimpleNamespace(
    id="int_sync_offline",
    status="completed",
    steps=[SimpleNamespace(text="Streaming lowers TTFT, improves UX, and enables early cancel.")],
    usage={"total_input_tokens": 14, "total_output_tokens": 12, "total_tokens": 26},
)


def run(live: bool) -> None:
    config = LabConfig.from_env()
    guard = FreeTierGuard(max_calls=2, min_delay_seconds=config.min_delay_seconds)
    client = create_genai_client(config) if live else None

    if live and client is not None:
        guard.before_call()
        t0 = time.perf_counter()
        stream = client.interactions.create(
            model=config.model,
            input=PROMPT,
            store=False,
            stream=True,
            generation_config={"thinking_level": "minimal"},
        )
        timed_events = []
        for event in stream:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            timed_events.append(
                {
                    "event_type": getattr(event, "event_type", ""),
                    "delta": getattr(event, "delta", None),
                    "status": getattr(event, "status", None),
                    "interaction": getattr(event, "interaction", None),
                    "elapsed_ms": elapsed_ms,
                }
            )
        stream_res = assemble_stream_events(timed_events)

        guard.before_call()
        t1 = time.perf_counter()
        sync_resp = client.interactions.create(
            model=config.model,
            input=PROMPT,
            store=False,
            generation_config={"thinking_level": "minimal"},
        )
        sync_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        sync_norm = normalize_interaction_payload(sync_resp)
    else:
        stream_res = assemble_stream_events(OFFLINE_STREAM_EVENTS)
        sync_norm = normalize_interaction_payload(OFFLINE_SYNC_INTERACTION)
        sync_ms = 345.0

    rows = [
        [
            "stream=True",
            stream_res["chunk_count"],
            stream_res["ttft_ms"],
            stream_res["total_ms"],
            stream_res["incomplete"],
            str(stream_res["full_text"])[:44],
        ],
        [
            "blocking (sync)",
            sync_norm["step_count"],
            sync_ms,
            sync_ms,
            sync_norm["status"] == "incomplete",
            str(sync_norm["output_text"])[:44],
        ],
    ]
    print(
        markdown_table(
            ["Mode", "Chunks/Steps", "TTFT (ms)", "Total (ms)", "Incomplete", "Preview"],
            rows,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3.2: Streaming TTFT vs blocking latency.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API (max 2 calls).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
