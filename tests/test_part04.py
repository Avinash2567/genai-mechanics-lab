from __future__ import annotations

from genai_lab.part04 import (
    FlatTicket,
    NestedTicketReport,
    ValidatedTicket,
    diff_schema_conformance,
    sanitize_schema,
    schema_complexity_stats,
    validate_and_repair,
)


def test_diff_schema_conformance() -> None:
    req = ("ticket_id", "title", "count")
    types = {"ticket_id": str, "title": str, "count": int}

    bad_syntax = diff_schema_conformance("{bad", req, types)
    assert bad_syntax["valid_json"] is False
    assert bad_syntax["schema_ok"] is False

    # bool is a subclass of int in Python; diff_schema_conformance must reject True for int.
    bool_as_int = diff_schema_conformance(
        '{"ticket_id": "T-1", "count": true, "extra_field": 1}',
        req,
        types,
    )
    assert bool_as_int["valid_json"] is True
    assert bool_as_int["schema_ok"] is False
    assert bool_as_int["missing"] == ["title"]
    assert bool_as_int["extra"] == ["extra_field"]
    assert len(bool_as_int["type_errors"]) == 1

    ok = diff_schema_conformance('{"ticket_id": "T-1", "title": "Bug", "count": 3}', req, types)
    assert ok == {
        "valid_json": True,
        "schema_ok": True,
        "missing": [],
        "extra": [],
        "type_errors": [],
    }


def test_sanitize_schema_and_complexity_stats() -> None:
    cleaned, removed = sanitize_schema(
        ValidatedTicket.model_json_schema(),
        drop_keys=("minLength", "maxLength"),
    )
    assert len(removed) == 4
    assert "minLength" not in str(cleaned)
    assert "maxLength" not in str(cleaned)

    flat_stats = schema_complexity_stats(FlatTicket.model_json_schema())
    nested_stats = schema_complexity_stats(NestedTicketReport.model_json_schema())

    assert flat_stats["max_depth"] == 1
    assert flat_stats["enums"] == 1
    assert flat_stats["nullable_fields"] == 1
    assert nested_stats["max_depth"] == 2
    assert nested_stats["properties"] > flat_stats["properties"]


def test_validate_and_repair_success_and_exhaustion() -> None:
    def repair_fn(attempt: int, feedback: str | None) -> str:
        if attempt == 1:
            return '{"ticket_id": "T1", "title": "Short", "severity": "high"}'
        assert feedback and "ticket_id" in feedback
        return '{"ticket_id": "TCK-99", "title": "Valid title", "severity": "high"}'

    parsed, log = validate_and_repair(repair_fn, ValidatedTicket, max_retries=2)
    assert parsed is not None
    assert parsed.ticket_id == "TCK-99"
    assert [entry["ok"] for entry in log] == [False, True]

    def always_bad(_attempt: int, _feedback: str | None) -> str:
        return '{"ticket_id": "X", "title": "No", "severity": "invalid"}'

    failed, fail_log = validate_and_repair(always_bad, ValidatedTicket, max_retries=2)
    assert failed is None
    assert len(fail_log) == 3
    assert all(not entry["ok"] for entry in fail_log)
