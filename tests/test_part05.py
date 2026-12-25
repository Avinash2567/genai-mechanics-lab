from __future__ import annotations

import json

import pytest

from genai_lab.part05 import (
    EmbeddingIndex,
    bookend_reorder,
    chunk_fixed_chars,
    chunk_token_aware,
    cosine_similarity,
    embed_text_offline,
    recall_at_k,
    run_rag_pipeline,
)


def test_cosine_similarity_and_embedding_index_guards() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0
    with pytest.raises(ValueError, match="Dimension mismatch"):
        cosine_similarity([1.0], [1.0, 2.0])

    idx = EmbeddingIndex(embedding_model="gemini-embedding-001", dims=32)
    v1 = embed_text_offline("rate limit free tier requests", dims=32)
    v2 = embed_text_offline("pydantic schema json validation", dims=32)
    idx.add("D1", "rate limit free tier", v1, embedding_model="gemini-embedding-001")
    idx.add("D2", "pydantic schema json", v2, embedding_model="gemini-embedding-001")

    q = embed_text_offline("free tier rate limit", dims=32)
    hits = idx.search(q, embedding_model="gemini-embedding-001", top_k=2)
    assert hits[0]["id"] == "D1"

    with pytest.raises(ValueError, match="Embedding space mismatch"):
        idx.add("D3", "bad model", v1, embedding_model="gemini-embedding-2")
    with pytest.raises(ValueError, match="Embedding space mismatch"):
        idx.search(q, embedding_model="gemini-embedding-2")
    with pytest.raises(ValueError, match="Vector dim mismatch"):
        idx.search([0.1, 0.2], embedding_model="gemini-embedding-001")


def test_chunking_and_recall_at_k() -> None:
    text = "Sentence one has facts. Sentence two continues the story. Sentence three ends it."
    fixed = chunk_fixed_chars(text, chunk_size=30, overlap=5, doc_id="docA")
    assert len(fixed) >= 2
    assert fixed[0]["doc_id"] == "docA"
    assert fixed[0]["char_len"] <= 30

    tok = chunk_token_aware(text, max_tokens=10, overlap_tokens=4, doc_id="docB")
    assert len(tok) >= 2
    assert all(c["est_tokens"] > 0 and c["chunk_id"].startswith("docB#t") for c in tok)

    assert recall_at_k(["docA", "docB", "docC"], "docB", k=1) == 0.0
    assert recall_at_k(["docA", "docB", "docC"], "docB", k=2) == 1.0


def test_bookend_reorder() -> None:
    assert bookend_reorder([0, 1, 2, 3, 4]) == [0, 2, 4, 3, 1]
    assert bookend_reorder(["a", "b"]) == ["a", "b"]


def test_run_rag_pipeline_statuses() -> None:
    idx = EmbeddingIndex(embedding_model="offline", dims=32)
    for did, txt in [
        ("D1", "Rate limit is 15 requests per minute."),
        ("D2", "Use store=False for stateless calls."),
        ("D3", "Thinking level minimal reduces latency."),
    ]:
        idx.add(did, txt, embed_text_offline(txt, dims=32), embedding_model="offline")

    q = embed_text_offline("rate limit requests", dims=32)

    valid_res = run_rag_pipeline(
        "rate limit?",
        idx,
        q,
        "offline",
        lambda _ctx, _att, _fb: json.dumps(
            {"answer": "Limit is 15 rpm [doc:D1].", "citations": ["D1"], "abstained": False}
        ),
        max_context_tokens=120,
        top_k=3,
    )
    assert valid_res["status"] == "grounded_with_citation"

    # Tight budget drops at least one chunk; citing a dropped chunk must fail as hallucinated.
    trimmed_res = run_rag_pipeline(
        "rate limit?",
        idx,
        q,
        "offline",
        lambda _ctx, _att, _fb: json.dumps(
            {"answer": "See [doc:D2] and [doc:D3].", "citations": ["D2", "D3"], "abstained": False}
        ),
        max_context_tokens=18,
        top_k=3,
    )
    assert len(trimmed_res["dropped_ids"]) >= 1
    dropped_target = trimmed_res["dropped_ids"][0]
    assert dropped_target in trimmed_res["hallucinated_ids"]
    assert trimmed_res["status"] == "hallucinated_citation"

    phantom_res = run_rag_pipeline(
        "rate limit?",
        idx,
        q,
        "offline",
        lambda _ctx, _att, _fb: json.dumps(
            {"answer": "Check [doc:D99].", "citations": ["D99"], "abstained": False}
        ),
        max_context_tokens=120,
        top_k=3,
    )
    assert phantom_res["status"] == "hallucinated_citation"
    assert phantom_res["hallucinated_ids"] == ["D99"]

    abstain_res = run_rag_pipeline(
        "enterprise SLA?",
        idx,
        q,
        "offline",
        lambda _ctx, _att, _fb: json.dumps(
            {"answer": "Insufficient information.", "citations": [], "abstained": True}
        ),
        max_context_tokens=120,
        top_k=3,
    )
    assert abstain_res["status"] == "safe_abstention"
