from __future__ import annotations

import argparse
import json
import os

from genai_lab.part04 import extract_steps_text, sanitize_schema
from genai_lab.part05 import (
    EmbeddingIndex,
    GroundedAnswer,
    embed_live,
    embed_text_offline,
    run_rag_pipeline,
)
from genai_lab.runtime import FreeTierGuard, LabConfig, create_genai_client, markdown_table

DOCS = [
    ("D1", "Free-tier rate limit is 15 requests per minute with 4.5s client delay."),
    ("D2", "Use store=False on interactions.create for stateless zero-retention calls."),
    ("D3", "Gemini 3.5+ ignores temperature and top_p; use thinking_level instead."),
    ("D4", "Pydantic validation catches schema errors after JSON decoding."),
]

CASES = [
    ("grounded_valid", "What is the free-tier rate limit?"),
    ("phantom_citation", "How do I keep interactions stateless?"),
    ("unanswerable_abstain", "What is the enterprise SLA penalty for Service Z?"),
]

OFFLINE_REPLIES = {
    "grounded_valid": json.dumps(
        {
            "answer": "The free-tier rate limit is 15 requests per minute [doc:D1].",
            "citations": ["D1"],
            "abstained": False,
        }
    ),
    "phantom_citation": json.dumps(
        {
            "answer": "Use store=False for stateless calls [doc:D99].",
            "citations": ["D99"],
            "abstained": False,
        }
    ),
    "unanswerable_abstain": json.dumps(
        {
            "answer": "Insufficient information in the provided context.",
            "citations": [],
            "abstained": True,
        }
    ),
}


def run(live: bool) -> None:
    config = LabConfig.from_env()
    embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001") if live else "offline-tf-32"
    guard = FreeTierGuard(max_calls=12, min_delay_seconds=config.min_delay_seconds)
    client = create_genai_client(config) if live else None
    clean_schema, _ = sanitize_schema(GroundedAnswer.model_json_schema(), ("minLength", "maxLength"))

    doc_vecs: list[tuple[str, str, list[float]]] = []
    for doc_id, text in DOCS:
        if live and client is not None:
            guard.before_call()
            vec = embed_live(client, embed_model, text)
        else:
            vec = embed_text_offline(text, dims=32)
        doc_vecs.append((doc_id, text, vec))

    index = EmbeddingIndex(embedding_model=embed_model, dims=len(doc_vecs[0][2]))
    for doc_id, text, vec in doc_vecs:
        index.add(doc_id, text, vec, embedding_model=embed_model)

    rows: list[list[object]] = []
    for case_name, query in CASES:
        if live and client is not None:
            guard.before_call()
            qvec = embed_live(client, embed_model, query)
        else:
            qvec = embed_text_offline(query, dims=32)

        def make_llm_fn(cname: str, qtext: str):
            def _call(context: str, _attempt: int, feedback: str | None) -> str:
                if live and client is not None:
                    guard.before_call()
                    prompt = (
                        f"Context:\n{context}\n\n"
                        "Answer ONLY from Context. Cite doc IDs in both `citations` and "
                        "`[doc:ID]` inline. If missing, set abstained=true and citations=[].\n"
                        f"Question: {qtext}"
                    )
                    if feedback:
                        prompt += f"\nFix validation error: {feedback}"
                    resp = client.interactions.create(
                        model=config.model,
                        input=prompt,
                        store=False,
                        response_format={"mime_type": "application/json", "schema": clean_schema},
                        generation_config={"thinking_level": "minimal"},
                    )
                    return extract_steps_text(resp)
                return OFFLINE_REPLIES[cname]

            return _call

        res = run_rag_pipeline(
            query=query,
            index=index,
            query_vector=qvec,
            embedding_model=embed_model,
            llm_fn=make_llm_fn(case_name, query),
            max_context_tokens=55,
            top_k=4,
        )
        rows.append(
            [
                case_name,
                ",".join(res["packed_ids"]),
                ",".join(res["dropped_ids"]) or "-",
                ",".join(res["valid_citations"]) or "-",
                ",".join(res["hallucinated_ids"]) or "-",
                res["status"],
            ]
        )

    print(
        markdown_table(
            ["Case", "Packed IDs", "Dropped IDs", "Valid Cites", "Hallucinated", "Status"],
            rows,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 5.3: End-to-end grounded RAG with citations.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API (max 12 calls).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
