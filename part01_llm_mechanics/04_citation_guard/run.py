from __future__ import annotations

import argparse

from genai_lab.part01 import classify_guard_outcome
from genai_lab.runtime import (
    FreeTierGuard,
    LabConfig,
    create_genai_client,
    extract_interaction_text,
    markdown_table,
)

DOCS = {
    "D1": "Service A supports up to 100 requests per minute on the free tier.",
    "D2": "Service A stores no user prompts when store=False is enabled.",
}

CASES = [
    ("answerable", "What is the free-tier rate limit for Service A?", True),
    ("unanswerable", "What is the enterprise SLA penalty for Service B?", False),
]

OFFLINE_OUTPUTS = {
    ("naive", "answerable"): "Service A supports 100 requests per minute.",
    ("naive", "unanswerable"): "Service B offers a 99.9% SLA with 10% credit [doc:D99].",
    ("strict", "answerable"): "Service A supports up to 100 requests per minute [doc:D1].",
    ("strict", "unanswerable"): "Insufficient information in the provided documents to answer.",
}


def _build_prompt(mode: str, question: str) -> str:
    context = "\n".join(f"[{doc_id}] {text}" for doc_id, text in DOCS.items())
    if mode == "naive":
        return f"Context:\n{context}\n\nQuestion: {question}\nAnswer concisely."
    return (
        f"Context:\n{context}\n\n"
        "Rules: Answer ONLY from the context above, cite sources as [doc:ID], "
        "and if the answer is missing say 'Insufficient information in the provided documents.'\n\n"
        f"Question: {question}"
    )


def run(live: bool) -> None:
    config = LabConfig.from_env()
    guard = FreeTierGuard(max_calls=4, min_delay_seconds=config.min_delay_seconds)
    client = create_genai_client(config) if live else None

    rows: list[list[object]] = []
    for mode in ("naive", "strict"):
        for case_name, question, answerable in CASES:
            if live and client is not None:
                guard.before_call()
                resp = client.interactions.create(
                    model=config.model,
                    input=_build_prompt(mode, question),
                    store=False,
                )
                text = extract_interaction_text(resp)
            else:
                text = OFFLINE_OUTPUTS[(mode, case_name)]
            outcome = classify_guard_outcome(text, DOCS.keys(), answerable=answerable)
            rows.append([mode, case_name, outcome, text[:60]])

    print(markdown_table(["Mode", "Case", "Outcome", "Response Preview"], rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 04: Citation & refusal guard.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API (max 4 calls).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
