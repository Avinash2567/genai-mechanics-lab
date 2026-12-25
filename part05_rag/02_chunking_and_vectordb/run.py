from __future__ import annotations

import argparse
import os

from genai_lab.part05 import (
    EmbeddingIndex,
    chunk_fixed_chars,
    chunk_token_aware,
    embed_live,
    embed_text_offline,
    recall_at_k,
)
from genai_lab.runtime import FreeTierGuard, LabConfig, create_genai_client, markdown_table

CORPUS = {
    "md_guide": (
        "# Deployment Guide\n"
        "Always run database migrations before shifting traffic. "
        "Zero-downtime rollouts require readiness probes on /healthz. "
        "Canary deployments route 5% of EU traffic to v42 for 15 minutes before full promotion. "
        "Rollback immediately if p99 latency exceeds 900ms."
    ),
    "py_client": (
        "def create_session(timeout_s: int = 10) -> dict:\n"
        "    # Configure retry budget for transient 429 and 503 responses.\n"
        "    return {'timeout': timeout_s, 'max_retries': 3, 'store': False}\n"
        "def verify_probe(path: str) -> bool:\n"
        "    return path == '/healthz'\n"
    ),
}

EVAL_QUERIES = [
    ("How long does canary deployment route 5% of EU traffic to v42?", "md_guide"),
    ("What max_retries value does create_session configure?", "py_client"),
]


def run(live: bool) -> None:
    config = LabConfig.from_env()
    embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001") if live else "offline-tf-32"
    guard = FreeTierGuard(max_calls=15, min_delay_seconds=config.min_delay_seconds)
    client = create_genai_client(config) if live else None

    strategies = [
        ("fixed_chars", lambda txt, doc_id: chunk_fixed_chars(txt, chunk_size=90, overlap=0, doc_id=doc_id)),
        (
            "token_aware_no_overlap",
            lambda txt, doc_id: chunk_token_aware(txt, max_tokens=22, overlap_tokens=0, doc_id=doc_id),
        ),
        (
            "token_aware_overlap",
            lambda txt, doc_id: chunk_token_aware(txt, max_tokens=22, overlap_tokens=6, doc_id=doc_id),
        ),
    ]

    q_vectors: list[tuple[str, str, list[float]]] = []
    for query, expected_doc in EVAL_QUERIES:
        if live and client is not None:
            guard.before_call()
            qvec = embed_live(client, embed_model, query)
        else:
            qvec = embed_text_offline(query, dims=32)
        q_vectors.append((expected_doc, query, qvec))

    rows: list[list[object]] = []
    for name, chunker in strategies:
        all_chunks = [c for doc_id, text in CORPUS.items() for c in chunker(text, doc_id)]
        avg_tokens = round(sum(c["est_tokens"] for c in all_chunks) / len(all_chunks), 1)

        vecs: list[list[float]] = []
        for chunk in all_chunks:
            if live and client is not None and guard.calls_made < guard.max_calls:
                guard.before_call()
                vecs.append(embed_live(client, embed_model, chunk["text"]))
            else:
                vecs.append(embed_text_offline(chunk["text"], dims=32))

        index = EmbeddingIndex(embedding_model=embed_model, dims=len(vecs[0]))
        for chunk, vec in zip(all_chunks, vecs, strict=True):
            index.add(
                chunk["chunk_id"],
                chunk["text"],
                vec,
                embedding_model=embed_model,
                metadata={"doc_id": chunk["doc_id"]},
            )

        r1_scores: list[float] = []
        r3_scores: list[float] = []
        for expected_doc, _query, qvec in q_vectors:
            hits = index.search(qvec, embedding_model=embed_model, top_k=3)
            doc_ids = [hit["metadata"]["doc_id"] for hit in hits]
            r1_scores.append(recall_at_k(doc_ids, expected_doc, k=1))
            r3_scores.append(recall_at_k(doc_ids, expected_doc, k=3))

        rows.append(
            [
                name,
                len(all_chunks),
                avg_tokens,
                f"{sum(r1_scores) / len(r1_scores):.0%}",
                f"{sum(r3_scores) / len(r3_scores):.0%}",
            ]
        )

    print(markdown_table(["Strategy", "Chunks", "Avg Est Tokens", "Recall@1", "Recall@3"], rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 5.2: Chunking strategies & Recall@k.")
    parser.add_argument("--live", action="store_true", help="Use live embed_content (max 15 calls).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
