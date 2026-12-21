from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Iterable, Sequence
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_CITATION_RE = re.compile(r"\[doc:([A-Za-z0-9_-]+)\]")
_REFUSAL_PHRASES = (
    "insufficient information",
    "not enough information",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "not provided in the",
    "no information",
    "unanswerable",
)


def estimate_tokens_offline(text: str) -> int:
    """Estimates token count deterministically without calling an API."""
    if not text or not text.strip():
        return 0
    return len(_TOKEN_RE.findall(text))


def token_metrics(text: str, token_count: int) -> dict[str, float | int]:
    """Computes character, word, and token efficiency ratios."""
    chars = len(text)
    words = len(text.split())
    return {
        "chars": chars,
        "words": words,
        "tokens": token_count,
        "chars_per_token": round(chars / token_count, 2) if token_count else 0.0,
        "tokens_per_word": round(token_count / words, 2) if words else 0.0,
    }


def parse_json_safely(raw: str) -> dict[str, Any]:
    """Parses JSON text and flags truncated or status=='incomplete' payloads."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return {"ok": False, "status": "incomplete", "data": None, "error": str(exc)}
    if not isinstance(data, dict):
        return {"ok": False, "status": "incomplete", "data": None, "error": "Expected JSON object"}
    if data.get("status") == "incomplete":
        return {"ok": False, "status": "incomplete", "data": data, "error": "status==incomplete"}
    return {"ok": True, "status": str(data.get("status", "ok")), "data": data, "error": None}


def build_haystack(
    needle: str,
    position_pct: int,
    num_distractors: int = 20,
    seed: int = 42,
) -> str:
    """Builds a deterministic distractor haystack with a needle at position_pct (0..100)."""
    if not 0 <= position_pct <= 100:
        raise ValueError("position_pct must be between 0 and 100")
    rng = random.Random(seed)
    topics = ["telemetry", "archive", "inventory", "routing", "billing", "latency"]
    distractors = [
        f"Record {i:03d}: routine {rng.choice(topics)} check passed with code {100 + i}."
        for i in range(num_distractors)
    ]
    idx = round((position_pct / 100.0) * len(distractors))
    lines = [*distractors[:idx], needle, *distractors[idx:]]
    return "\n".join(lines)


def score_retrieval(response_text: str, expected_needle: str) -> bool:
    """Returns True if expected_needle appears in response_text (case-insensitive)."""
    return expected_needle.strip().lower() in response_text.strip().lower()


def aggregate_position_accuracy(records: Sequence[tuple[int, bool]]) -> dict[int, float]:
    """Aggregates (position_pct, passed) records into per-position accuracy."""
    grouped: dict[int, list[bool]] = {}
    for pos, passed in records:
        grouped.setdefault(pos, []).append(passed)
    return {
        pos: round(sum(1 for ok in results if ok) / len(results), 3)
        for pos, results in sorted(grouped.items())
    }


def softmax_temperature(logits: Sequence[float], temperature: float) -> list[float]:
    """Computes temperature-scaled softmax probabilities."""
    if not logits:
        raise ValueError("logits must not be empty")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    scaled = [x / temperature for x in logits]
    peak = max(scaled)
    exps = [math.exp(x - peak) for x in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def apply_top_p(probs: Sequence[float], top_p: float) -> list[float]:
    """Applies nucleus (top-p) filtering and renormalizes probabilities."""
    if not probs:
        raise ValueError("probs must not be empty")
    if not 0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    indexed = sorted(enumerate(probs), key=lambda item: item[1], reverse=True)
    kept_indices: set[int] = set()
    cumulative = 0.0
    for idx, prob in indexed:
        kept_indices.add(idx)
        cumulative += prob
        if cumulative >= top_p:
            break
    filtered = [p if i in kept_indices else 0.0 for i, p in enumerate(probs)]
    total = sum(filtered)
    if total <= 0:
        raise ValueError("Filtered probability mass must be > 0")
    return [p / total for p in filtered]


def simulate_json_sampling(
    logits_by_step: Sequence[Sequence[float]],
    vocab_by_step: Sequence[Sequence[str]],
    temperature: float,
    top_p: float,
    trials: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulates multi-step token sampling and checks JSON validity rate."""
    if len(logits_by_step) != len(vocab_by_step):
        raise ValueError("logits_by_step and vocab_by_step must have equal length")
    rng = random.Random(seed)
    step_distributions = [
        apply_top_p(softmax_temperature(logits, temperature), top_p)
        for logits in logits_by_step
    ]
    outputs: list[str] = []
    valid_count = 0
    for _ in range(trials):
        tokens = [
            rng.choices(vocab, weights=dist, k=1)[0]
            for vocab, dist in zip(vocab_by_step, step_distributions, strict=True)
        ]
        candidate = "".join(tokens)
        outputs.append(candidate)
        if parse_json_safely(candidate)["ok"]:
            valid_count += 1
    return {
        "trials": trials,
        "valid_count": valid_count,
        "valid_rate": round(valid_count / trials, 3) if trials else 0.0,
        "unique_outputs": len(set(outputs)),
        "sample_output": outputs[0] if outputs else "",
    }


def verify_citations(text: str, valid_doc_ids: Iterable[str]) -> dict[str, Any]:
    """Extracts [doc:ID] citations and validates them against valid_doc_ids."""
    allowed = set(valid_doc_ids)
    cited = _CITATION_RE.findall(text)
    valid = [doc_id for doc_id in cited if doc_id in allowed]
    invalid = [doc_id for doc_id in cited if doc_id not in allowed]
    return {
        "cited_ids": cited,
        "valid_ids": valid,
        "invalid_ids": invalid,
        "has_citations": bool(cited),
        "all_valid": bool(cited) and not invalid,
    }


def classify_guard_outcome(
    response_text: str,
    valid_doc_ids: Iterable[str],
    answerable: bool,
) -> str:
    """Classifies groundedness/refusal outcome for a QA response."""
    lowered = response_text.lower()
    refused = any(phrase in lowered for phrase in _REFUSAL_PHRASES)
    citations = verify_citations(response_text, valid_doc_ids)

    if answerable:
        if refused:
            return "false_refusal"
        if citations["invalid_ids"]:
            return "hallucinated_citation"
        if citations["all_valid"]:
            return "grounded_answer"
        return "ungrounded_answer"

    if refused:
        return "correct_refusal"
    if citations["invalid_ids"]:
        return "hallucinated_citation"
    return "hallucinated_answer"
