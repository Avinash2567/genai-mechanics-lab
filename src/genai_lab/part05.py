from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from pydantic import BaseModel

from genai_lab.part01 import estimate_tokens_offline, verify_citations
from genai_lab.part04 import validate_and_repair

T = TypeVar("T")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Computes cosine similarity in pure Python; returns 0.0 on zero norm."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Dimension mismatch: {len(vec_a)} != {len(vec_b)}")
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def embed_text_offline(text: str, dims: int = 32) -> list[float]:
    """Deterministic L2-normalized hashed term-frequency vector for offline RAG."""
    if dims <= 0:
        raise ValueError("dims must be > 0")
    vec = [0.0] * dims
    for token in _WORD_RE.findall(text.lower()):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "little") % dims
        vec[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0.0 else vec


def embed_live(client: Any, model: str, text: str) -> list[float]:
    """Calls client.models.embed_content and extracts the embedding vector safely."""
    resp = client.models.embed_content(model=model, contents=text)
    embeddings = getattr(resp, "embeddings", None)
    if isinstance(embeddings, list) and embeddings:
        values = getattr(embeddings[0], "values", None)
        if values is not None:
            return [float(v) for v in values]
    single = getattr(resp, "embedding", None)
    values = getattr(single, "values", None) if single is not None else None
    if values is not None:
        return [float(v) for v in values]
    raise RuntimeError("Could not extract embedding values from embed_content response.")


class EmbeddingIndex:
    """In-memory vector index that enforces a single embedding model and dimension."""

    def __init__(self, embedding_model: str, dims: int) -> None:
        if dims <= 0:
            raise ValueError("dims must be > 0")
        self.embedding_model = embedding_model
        self.dims = dims
        self._records: list[dict[str, Any]] = []

    def _validate(self, vector: Sequence[float], embedding_model: str) -> None:
        if embedding_model != self.embedding_model:
            raise ValueError(
                f"Embedding space mismatch: expected {self.embedding_model!r}, "
                f"got {embedding_model!r}"
            )
        if len(vector) != self.dims:
            raise ValueError(f"Vector dim mismatch: expected {self.dims}, got {len(vector)}")

    def add(
        self,
        item_id: str,
        text: str,
        vector: Sequence[float],
        embedding_model: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._validate(vector, embedding_model)
        self._records.append(
            {
                "id": item_id,
                "text": text,
                "vector": [float(v) for v in vector],
                "metadata": metadata or {},
            }
        )

    def search(
        self,
        query_vector: Sequence[float],
        embedding_model: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        self._validate(query_vector, embedding_model)
        scored = [
            {
                **rec,
                "score": round(cosine_similarity(query_vector, rec["vector"]), 4),
            }
            for rec in self._records
        ]
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]


def _make_chunk(
    chunk_id: str,
    doc_id: str,
    text: str,
    start: int,
    end: int,
) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "text": text,
        "char_len": len(text),
        "est_tokens": estimate_tokens_offline(text),
        "start": start,
        "end": end,
    }


def chunk_fixed_chars(
    text: str,
    chunk_size: int = 120,
    overlap: int = 0,
    doc_id: str = "doc",
) -> list[dict[str, Any]]:
    """Splits text into fixed character-width chunks with optional overlap."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap
    for idx, start in enumerate(range(0, len(text), step)):
        end = min(len(text), start + chunk_size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(_make_chunk(f"{doc_id}#c{idx}", doc_id, piece, start, end))
        if end >= len(text):
            break
    return chunks


def chunk_token_aware(
    text: str,
    max_tokens: int = 36,
    overlap_tokens: int = 8,
    doc_id: str = "doc",
) -> list[dict[str, Any]]:
    """Splits text along sentence/line boundaries respecting max_tokens and overlap_tokens."""
    if max_tokens <= 0 or overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("Require max_tokens > 0 and 0 <= overlap_tokens < max_tokens")

    raw_units = [u.strip() for u in _SENTENCE_SPLIT_RE.split(text.strip()) if u.strip()]
    units: list[tuple[str, int, int]] = []
    cursor = 0
    for unit in raw_units:
        if estimate_tokens_offline(unit) <= max_tokens:
            pos = text.find(unit, cursor)
            start = pos if pos != -1 else cursor
            end = start + len(unit)
            units.append((unit, start, end))
            cursor = end
        else:
            words = unit.split()
            buf: list[str] = []
            for word in words:
                candidate = " ".join([*buf, word])
                if buf and estimate_tokens_offline(candidate) > max_tokens:
                    seg = " ".join(buf)
                    pos = text.find(seg, cursor)
                    start = pos if pos != -1 else cursor
                    end = start + len(seg)
                    units.append((seg, start, end))
                    cursor = end
                    buf = [word]
                else:
                    buf.append(word)
            if buf:
                seg = " ".join(buf)
                pos = text.find(seg, cursor)
                start = pos if pos != -1 else cursor
                end = start + len(seg)
                units.append((seg, start, end))
                cursor = end

    chunks: list[dict[str, Any]] = []
    i = 0
    chunk_idx = 0
    while i < len(units):
        group: list[tuple[str, int, int]] = []
        tok_total = 0
        j = i
        while j < len(units):
            u_text, _, _ = units[j]
            u_toks = estimate_tokens_offline(u_text)
            if group and tok_total + u_toks > max_tokens:
                break
            group.append(units[j])
            tok_total += u_toks
            j += 1

        joined = " ".join(g[0] for g in group)
        chunks.append(_make_chunk(f"{doc_id}#t{chunk_idx}", doc_id, joined, group[0][1], group[-1][2]))
        chunk_idx += 1
        if j >= len(units):
            break

        carry = 0
        back = j
        while back > i + 1 and overlap_tokens > 0:
            prev_toks = estimate_tokens_offline(units[back - 1][0])
            if carry + prev_toks > overlap_tokens:
                break
            carry += prev_toks
            back -= 1
        i = back if back < j else j

    return chunks


def recall_at_k(retrieved_doc_ids: Sequence[str], expected_doc_id: str, k: int) -> float:
    """Returns 1.0 if expected_doc_id appears within the top-k retrieved IDs."""
    if k <= 0:
        return 0.0
    return 1.0 if expected_doc_id in list(retrieved_doc_ids)[:k] else 0.0


def bookend_reorder(chunks: Sequence[T]) -> list[T]:
    """Reorders chunks so highest-ranked items sit at the start and end."""
    left = [chunk for idx, chunk in enumerate(chunks) if idx % 2 == 0]
    right = [chunk for idx, chunk in enumerate(chunks) if idx % 2 == 1]
    return [*left, *reversed(right)]


class GroundedAnswer(BaseModel):
    answer: str
    citations: list[str]
    abstained: bool


def run_rag_pipeline(
    query: str,
    index: EmbeddingIndex,
    query_vector: Sequence[float],
    embedding_model: str,
    llm_fn: Callable[[str, int, str | None], str],
    max_context_tokens: int = 160,
    top_k: int = 4,
) -> dict[str, Any]:
    """Runs search -> bookend_reorder -> budget pack -> validate_and_repair -> citation check."""
    hits = index.search(query_vector, embedding_model=embedding_model, top_k=top_k)
    ordered = bookend_reorder(hits)

    packed_chunks: list[dict[str, Any]] = []
    packed_ids: list[str] = []
    dropped_ids: list[str] = []
    used_tokens = 0

    for hit in ordered:
        line = f"[doc:{hit['id']}] {hit['text']}"
        cost = estimate_tokens_offline(line)
        if used_tokens + cost <= max_context_tokens:
            packed_chunks.append(hit)
            packed_ids.append(str(hit["id"]))
            used_tokens += cost
        else:
            dropped_ids.append(str(hit["id"]))

    context = "\n".join(f"[doc:{c['id']}] {c['text']}" for c in packed_chunks)
    parsed, attempts = validate_and_repair(
        lambda attempt, fb: llm_fn(context, attempt, fb),
        GroundedAnswer,
        max_retries=2,
    )

    if not isinstance(parsed, GroundedAnswer):
        return {
            "query": query,
            "status": "schema_failed",
            "packed_ids": packed_ids,
            "dropped_ids": dropped_ids,
            "valid_citations": [],
            "hallucinated_ids": [],
            "parsed": None,
            "attempts": attempts,
        }

    allowed_ids = set(packed_ids)
    inline = verify_citations(parsed.answer, allowed_ids)
    all_cited = list(dict.fromkeys([*parsed.citations, *inline["cited_ids"]]))
    hallucinated_ids = [cid for cid in all_cited if cid not in allowed_ids]
    valid_citations = [cid for cid in all_cited if cid in allowed_ids]

    if hallucinated_ids:
        status = "hallucinated_citation"
    elif parsed.abstained:
        status = "safe_abstention"
    elif valid_citations:
        status = "grounded_with_citation"
    else:
        status = "missing_citation"

    return {
        "query": query,
        "status": status,
        "packed_ids": packed_ids,
        "dropped_ids": dropped_ids,
        "valid_citations": valid_citations,
        "hallucinated_ids": hallucinated_ids,
        "parsed": parsed,
        "attempts": attempts,
    }
