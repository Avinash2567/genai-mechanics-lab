from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from genai_lab.part05 import (
    EmbeddingIndex,
    chunk_token_aware,
    embed_text_offline,
)

DEFAULT_DOCS: dict[str, str] = {
    "api_limits": (
        "API rate limit is 15 requests per minute on the free tier and 600 rpm on the paid tier."
    ),
    "backups": (
        "Automated database backups run daily at 02:00 UTC with 30-day point-in-time retention."
    ),
    "auth": (
        "API authentication requires Bearer tokens rotated every 90 days; "
        "store=False disables prompt retention."
    ),
    "slas": (
        "Standard tier targets 99.9% monthly uptime; "
        "enterprise tier guarantees 99.95% uptime with 10% credit."
    ),
}


def load_docs(docs_dir: str | Path | None = None) -> dict[str, str]:
    """Loads .md/.txt files from docs_dir, or returns DEFAULT_DOCS when omitted."""
    if docs_dir is None:
        return dict(DEFAULT_DOCS)
    path = Path(docs_dir)
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"Docs directory not found: {path}")
    docs: dict[str, str] = {}
    for file_path in sorted(path.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in (".md", ".txt"):
            content = file_path.read_text(encoding="utf-8").strip()
            if content:
                docs[file_path.stem] = content
    if not docs:
        raise FileNotFoundError(f"No non-empty .md or .txt files found in {path}")
    return docs


def build_knowledge_index(
    docs: dict[str, str],
    embedding_model: str = "offline-hash-32",
    dims: int = 32,
    max_tokens: int = 48,
    overlap_tokens: int = 8,
    embed_fn: Callable[[str], list[float]] | None = None,
) -> EmbeddingIndex:
    """Chunks docs with chunk_token_aware and populates an EmbeddingIndex."""
    embed = embed_fn or (lambda txt: embed_text_offline(txt, dims=dims))
    chunks = [
        chunk
        for doc_id, text in docs.items()
        for chunk in chunk_token_aware(
            text, max_tokens=max_tokens, overlap_tokens=overlap_tokens, doc_id=doc_id
        )
    ]
    if not chunks:
        raise ValueError("No chunks produced from docs")
    vectors = [embed(chunk["text"]) for chunk in chunks]
    index = EmbeddingIndex(embedding_model=embedding_model, dims=len(vectors[0]))
    for chunk, vec in zip(chunks, vectors, strict=True):
        index.add(
            chunk["chunk_id"],
            chunk["text"],
            vec,
            embedding_model=embedding_model,
            metadata={"doc_id": chunk["doc_id"]},
        )
    return index


def render_answer(result: dict[str, Any], fmt: str = "text") -> str:
    """Renders a RAG pipeline result as structured JSON or readable cited text."""
    parsed = result.get("parsed")
    answer = parsed.answer if parsed is not None else ""
    citations = list(result.get("valid_citations") or [])
    abstained = bool(parsed.abstained) if parsed is not None else False
    hallucinated_ids = list(result.get("hallucinated_ids") or [])
    est_cost_usd = float(result.get("est_cost_usd", 0.0))

    if fmt == "json":
        payload = {
            "status": result.get("status", "unknown"),
            "answer": answer,
            "citations": citations,
            "abstained": abstained,
            "packed_ids": result.get("packed_ids", []),
            "dropped_ids": result.get("dropped_ids", []),
            "hallucinated_ids": hallucinated_ids,
            "est_cost_usd": round(est_cost_usd, 6),
        }
        return json.dumps(payload, indent=2)

    if fmt == "text":
        lines: list[str] = []
        if hallucinated_ids:
            lines.append(
                f"WARNING: Hallucinated citations detected: {', '.join(hallucinated_ids)}"
            )
        if abstained:
            lines.append(
                f"Abstained: {answer or 'Insufficient information in the provided context.'}"
            )
        else:
            cite_tags = " ".join(f"[doc:{cid}]" for cid in citations)
            lines.append(f"{answer} {cite_tags}".strip() if cite_tags else answer)
            if citations:
                lines.append(f"Sources: {', '.join(f'[doc:{cid}]' for cid in citations)}")
        return "\n".join(lines)

    raise ValueError(f"Unsupported format: {fmt!r}")


def run_eval_suite(
    cases: Sequence[dict[str, Any]],
    runner_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Runs golden eval cases and aggregates pass rate, hallucinations, and USD cost."""
    rows: list[list[Any]] = []
    pass_count = 0
    hallucinations = 0
    total_cost_usd = 0.0

    for case in cases:
        res = runner_fn(case)
        actual = str(res.get("status", "unknown"))
        expected = str(case["expected_status"])
        passed = actual == expected
        if passed:
            pass_count += 1
        if actual == "hallucinated_citation" or bool(res.get("hallucinated_ids")):
            hallucinations += 1
        cost = float(res.get("est_cost_usd", 0.0))
        total_cost_usd += cost
        rows.append(
            [
                case["id"],
                case["kind"],
                expected,
                actual,
                "PASS" if passed else "FAIL",
                f"${cost:.6f}",
            ]
        )

    total = len(cases)
    return {
        "rows": rows,
        "pass_count": pass_count,
        "total": total,
        "pass_rate_pct": round((pass_count / total) * 100.0, 1) if total else 0.0,
        "hallucinations": hallucinations,
        "total_cost_usd": round(total_cost_usd, 6),
    }
