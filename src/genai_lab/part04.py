from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Iterable
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, ValidationError


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class FlatTicket(BaseModel):
    ticket_id: str
    title: str
    severity: Severity
    assignee: str | None = None


class TicketImpact(BaseModel):
    service: str
    affected_users: int


class NestedTicketReport(BaseModel):
    ticket_id: str
    severity: Severity
    assignee: str | None = None
    impact: TicketImpact
    tags: list[str]


class ValidatedTicket(BaseModel):
    ticket_id: str = Field(min_length=4, max_length=16)
    title: str = Field(min_length=5, max_length=80)
    severity: Severity


def extract_steps_text(interaction: Any) -> str:
    """Extracts text from a client.interactions.create response using .steps."""
    steps = getattr(interaction, "steps", None) or []
    parts: list[str] = []
    for step in steps:
        text = step.get("text") if isinstance(step, dict) else getattr(step, "text", None)
        if isinstance(text, str) and text:
            parts.append(text)
    if parts:
        return "\n".join(parts)
    fallback = getattr(interaction, "text", None)
    return fallback if isinstance(fallback, str) else ""


def _matches_expected_type(value: Any, expected: type | tuple[type, ...]) -> bool:
    expected_tuple = expected if isinstance(expected, tuple) else (expected,)
    if isinstance(value, bool) and bool not in expected_tuple:
        return False
    return isinstance(value, expected_tuple)


def diff_schema_conformance(
    raw_text: str,
    required_keys: Iterable[str],
    expected_types: dict[str, type | tuple[type, ...]],
) -> dict[str, Any]:
    """Parses JSON and checks missing keys, extra keys, and Python type conformance."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()

    req = list(required_keys)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return {
            "valid_json": False,
            "schema_ok": False,
            "missing": req,
            "extra": [],
            "type_errors": [],
        }

    if not isinstance(data, dict):
        return {
            "valid_json": False,
            "schema_ok": False,
            "missing": req,
            "extra": [],
            "type_errors": ["root: expected JSON object"],
        }

    allowed = set(req) | set(expected_types.keys())
    missing = sorted(set(req) - set(data.keys()))
    extra = sorted(set(data.keys()) - allowed)
    type_errors: list[str] = []
    for key, exp_type in expected_types.items():
        if key in data and not _matches_expected_type(data[key], exp_type):
            type_errors.append(f"{key}: got {type(data[key]).__name__}")

    return {
        "valid_json": True,
        "schema_ok": not missing and not extra and not type_errors,
        "missing": missing,
        "extra": extra,
        "type_errors": type_errors,
    }


def sanitize_schema(
    schema: dict[str, Any],
    drop_keys: Iterable[str],
) -> tuple[dict[str, Any], list[str]]:
    """Recursively strips unsupported JSON Schema keys and records removed paths."""
    drop_set = set(drop_keys)
    removed_paths: list[str] = []

    def _walk(node: Any, path: str) -> Any:
        if isinstance(node, dict):
            cleaned: dict[str, Any] = {}
            for k, v in node.items():
                child_path = f"{path}.{k}" if path else k
                if k in drop_set:
                    removed_paths.append(child_path)
                    continue
                cleaned[k] = _walk(v, child_path)
            return cleaned
        if isinstance(node, list):
            return [_walk(item, f"{path}[]") for item in node]
        return copy.deepcopy(node)

    return _walk(schema, ""), removed_paths


def schema_complexity_stats(schema: dict[str, Any]) -> dict[str, int]:
    """Computes max_depth, properties, enums, and nullable_fields for a JSON Schema."""
    defs = schema.get("$defs") or schema.get("definitions") or {}
    stats = {"max_depth": 0, "properties": 0, "enums": 0, "nullable_fields": 0}

    def _is_nullable(prop_schema: dict[str, Any]) -> bool:
        if prop_schema.get("type") == "null":
            return True
        if isinstance(prop_schema.get("type"), list) and "null" in prop_schema["type"]:
            return True
        for branch_key in ("anyOf", "oneOf"):
            branches = prop_schema.get(branch_key)
            if isinstance(branches, list) and any(
                isinstance(b, dict) and b.get("type") == "null" for b in branches
            ):
                return True
        return False

    def _resolve(node: dict[str, Any], seen: frozenset[str]) -> dict[str, Any]:
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            name = ref.split("/")[-1]
            if name in defs and name not in seen:
                return defs[name]
        return node

    def _walk(node: dict[str, Any], depth: int, seen: frozenset[str]) -> None:
        resolved = _resolve(node, seen)
        ref = node.get("$ref")
        next_seen = seen | {ref.split("/")[-1]} if isinstance(ref, str) else seen

        if "enum" in resolved:
            stats["enums"] += 1

        props = resolved.get("properties")
        if isinstance(props, dict) and props:
            stats["max_depth"] = max(stats["max_depth"], depth)
            stats["properties"] += len(props)
            for prop_schema in props.values():
                if isinstance(prop_schema, dict):
                    if _is_nullable(prop_schema):
                        stats["nullable_fields"] += 1
                    _walk(prop_schema, depth + 1, next_seen)

        for branch_key in ("anyOf", "oneOf", "allOf"):
            branches = resolved.get(branch_key)
            if isinstance(branches, list):
                for branch in branches:
                    if isinstance(branch, dict):
                        _walk(branch, depth, next_seen)

        items = resolved.get("items")
        if isinstance(items, dict):
            _walk(items, depth, next_seen)

    _walk(schema, 1, frozenset())
    return stats


def validate_and_repair(
    call_fn: Callable[[int, str | None], str],
    model_cls: type[BaseModel],
    max_retries: int = 2,
) -> tuple[BaseModel | None, list[dict[str, Any]]]:
    """Validates JSON output with Pydantic and feeds ValidationError back on retry."""
    attempts_log: list[dict[str, Any]] = []
    feedback: str | None = None

    for attempt in range(1, max_retries + 2):
        raw = call_fn(attempt, feedback)
        try:
            parsed = model_cls.model_validate_json(raw)
            attempts_log.append({"attempt": attempt, "ok": True, "error": ""})
            return parsed, attempts_log
        except ValidationError as exc:
            concise = "; ".join(
                f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                for err in exc.errors()[:3]
            )
            feedback = concise
            attempts_log.append({"attempt": attempt, "ok": False, "error": concise})

    return None, attempts_log
