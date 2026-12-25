from __future__ import annotations

import argparse
import os

from genai_lab.part05 import EmbeddingIndex, embed_live, embed_text_offline
from genai_lab.runtime import FreeTierGuard, LabConfig, create_genai_client, markdown_table

DOCS = [
    ("D1", "Free-tier rate limit is 15 requests per minute with 4.5s client delay."),
    ("D2", "Use store=False on interactions.create for stateless zero-retention calls."),
    ("D3", "Gemini 3.5+ ignores temperature and top_p; use thinking_level instead."),
    ("D4", "Pydantic validation catches length and enum errors after JSON decoding."),
    ("D5", "Cosine similarity compares normalized embedding vectors in the same space."),
    ("D6", "Token-aware chunking preserves sentence boundaries to avoid splitting facts."),
]

QUERIES = [
    "How do I keep interactions stateless?",
    "Why is temperature ignored on Gemini 3.5?",
    "How do we compare embedding vectors?",
]


def run(live: bool) -> None:
    config = LabConfig.from_env()
    embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001") if live else "offline-tf-32"
    guard = FreeTierGuard(max_calls=9, min_delay_seconds=config.min_delay_seconds)
    client = create_genai_client(config) if live else None

    doc_vectors: list[tuple[str, str, list[float]]] = []
    for doc_id, text in DOCS:
        if live and client is not None:
            guard.before_call()
            vec = embed_live(client, embed_model, text)
        else:
            vec = embed_text_offline(text, dims=32)
        doc_vectors.append((doc_id, text, vec))

    index = EmbeddingIndex(embedding_model=embed_model, dims=len(doc_vectors[0][2]))
    for doc_id, text, vec in doc_vectors:
        index.add(doc_id, text, vec, embedding_model=embed_model)

    rows: list[list[object]] = []
    for query in QUERIES:
        if live and client is not None:
            guard.before_call()
            qvec = embed_live(client, embed_model, query)
        else:
            qvec = embed_text_offline(query, dims=32)
        hits = index.search(qvec, embedding_model=embed_model, top_k=2)
        top1 = hits[0]
        top2 = hits[1]
        rows.append(
            [
                query[:36],
                f"{top1['id']} ({top1['score']})",
                f"{top2['id']} ({top2['score']})",
            ]
        )

    print(markdown_table(["Query", "Top-1 (Score)", "Top-2 (Score)"], rows))

    guard_rows: list[list[object]] = []
    try:
        index.search(doc_vectors[0][2], embedding_model="gemini-embedding-2", top_k=1)
    except ValueError as exc:
        guard_rows.append(["model_mismatch", "ValueError", str(exc)])
    try:
        index.add("D_BAD", "bad dims", [0.1, 0.2], embedding_model=embed_model)
    except ValueError as exc:
        guard_rows.append(["dim_mismatch", "ValueError", str(exc)])

    print("\nEmbedding Space Guard:")
    print(markdown_table(["Check", "Exception", "Message"], guard_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 5.1: Embeddings & cosine search.")
    parser.add_argument("--live", action="store_true", help="Use live embed_content (max 9 calls).")
    args = parser.parse_args()
    run(live=args.live)


if __name__ == "__main__":
    main()
