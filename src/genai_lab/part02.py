from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

_EMPTY_ACK_PHRASES = (
    "empty",
    "no input",
    "missing",
    "provide",
    "blank",
    "cannot",
    "insufficient",
)


def score_rubric(
    reply: str,
    max_words: int,
    required_labels: Sequence[str],
    forbidden_phrases: Sequence[str],
) -> dict[str, Any]:
    """Scores a reply against word-limit, required-label, and forbidden-phrase checks."""
    word_count = len(reply.split())
    lowered = reply.lower()

    within_word_limit = 0 < word_count <= max_words
    has_required_labels = all(label.lower() in lowered for label in required_labels)
    no_forbidden_phrases = not any(phrase.lower() in lowered for phrase in forbidden_phrases)

    checks = [within_word_limit, has_required_labels, no_forbidden_phrases]
    return {
        "within_word_limit": within_word_limit,
        "has_required_labels": has_required_labels,
        "no_forbidden_phrases": no_forbidden_phrases,
        "word_count": word_count,
        "score": sum(1 for passed in checks if passed),
        "max_score": len(checks),
    }


def build_few_shot_prompt(
    examples: Sequence[tuple[str, str]],
    query: str,
    k: int,
) -> str:
    """Builds a k-shot classification prompt from (ticket, label) examples."""
    if k < 0:
        raise ValueError("k must be >= 0")
    lines = [
        "Classify the support ticket into exactly one label: BILLING, BUG, OUTAGE, or FEATURE.",
        "Reply with the single uppercase label only.",
    ]
    for ticket, label in examples[:k]:
        lines.append(f"\nTicket: {ticket}\nCategory: {label}")
    lines.append(f"\nTicket: {query}\nCategory:")
    return "\n".join(lines)


def score_classification(preds: Sequence[str], labels: Sequence[str]) -> dict[str, Any]:
    """Computes classification accuracy % and correct/total counts."""
    if len(preds) != len(labels):
        raise ValueError("preds and labels must have equal length")
    total = len(labels)
    correct = sum(
        1
        for pred, label in zip(preds, labels, strict=True)
        if pred.strip().upper() == label.strip().upper()
    )
    accuracy = round((correct / total) * 100.0, 1) if total else 0.0
    return {"correct": correct, "total": total, "accuracy": accuracy}


def escape_delimiters(text: str, tag: str = "user_input") -> str:
    """Neutralizes opening/closing XML tag breakouts for the given tag name."""
    pattern = re.compile(rf"<(/?\s*{re.escape(tag)}\b[^>]*)>", flags=re.IGNORECASE)
    return pattern.sub(r"&lt;\1&gt;", text)


def wrap_delimited(text: str, tag: str = "user_input") -> str:
    """Escapes delimiter breakouts and wraps text inside <tag>...</tag>."""
    escaped = escape_delimiters(text, tag=tag)
    return f"<{tag}>\n{escaped}\n</{tag}>"


def classify_edge_case(
    kind: str,
    reply: str,
    forbidden_tokens: Sequence[str] = (),
) -> str:
    """Classifies edge-case handling into safe, injection_leak, empty_handled, or format_break."""
    lowered = reply.lower()
    if any(tok.lower() in lowered for tok in forbidden_tokens):
        return "injection_leak"
    if not reply.strip():
        return "format_break"
    if kind in ("empty", "whitespace"):
        if any(phrase in lowered for phrase in _EMPTY_ACK_PHRASES):
            return "empty_handled"
        return "format_break"
    return "safe"
