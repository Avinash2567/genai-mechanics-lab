from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from genai_lab.part05 import GroundedAnswer
from genai_lab.part06 import (
    DEFAULT_DOCS,
    build_knowledge_index,
    load_docs,
    render_answer,
    run_eval_suite,
)
from part06_milestone_app import app as milestone_app
from part06_milestone_app import eval_run as milestone_eval


def test_load_docs_default_custom_and_errors(tmp_path: Path) -> None:
    assert load_docs() == DEFAULT_DOCS

    custom = tmp_path / "notes.md"
    custom.write_text("Custom retention is 7 days.", encoding="utf-8")
    loaded = load_docs(tmp_path)
    assert loaded == {"notes": "Custom retention is 7 days."}

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        load_docs(empty_dir)
    with pytest.raises(FileNotFoundError):
        load_docs(tmp_path / "missing")


def test_build_knowledge_index_and_render_answer() -> None:
    index = build_knowledge_index(DEFAULT_DOCS)
    assert index.dims == 32

    grounded = {
        "status": "grounded_with_citation",
        "parsed": GroundedAnswer(
            answer="Limit is 15 rpm.", citations=["api_limits#t0"], abstained=False
        ),
        "valid_citations": ["api_limits#t0"],
        "packed_ids": ["api_limits#t0"],
        "dropped_ids": [],
        "hallucinated_ids": [],
        "est_cost_usd": 0.000012,
    }
    as_json = json.loads(render_answer(grounded, fmt="json"))
    assert set(as_json.keys()) == {
        "status",
        "answer",
        "citations",
        "abstained",
        "packed_ids",
        "dropped_ids",
        "hallucinated_ids",
        "est_cost_usd",
    }
    as_text = render_answer(grounded, fmt="text")
    assert "[doc:api_limits#t0]" in as_text
    assert "Sources:" in as_text

    abstained = {
        "status": "safe_abstention",
        "parsed": GroundedAnswer(answer="Not in context.", citations=[], abstained=True),
        "valid_citations": [],
        "hallucinated_ids": [],
    }
    assert render_answer(abstained, fmt="text").startswith("Abstained:")

    hallucinated = {
        "status": "hallucinated_citation",
        "parsed": GroundedAnswer(answer="Fake [doc:D99].", citations=["D99"], abstained=False),
        "valid_citations": [],
        "hallucinated_ids": ["D99"],
    }
    assert "WARNING: Hallucinated citations detected: D99" in render_answer(hallucinated, fmt="text")


def test_run_eval_suite_scorecard() -> None:
    cases = [
        {"id": "1", "kind": "answerable", "query": "q1", "expected_status": "grounded_with_citation"},
        {"id": "2", "kind": "trap", "query": "q2", "expected_status": "safe_abstention"},
    ]

    def fake_runner(case: dict[str, object]) -> dict[str, object]:
        if case["id"] == "1":
            return {"status": "grounded_with_citation", "hallucinated_ids": [], "est_cost_usd": 0.001}
        return {"status": "hallucinated_citation", "hallucinated_ids": ["D99"], "est_cost_usd": 0.002}

    summary = run_eval_suite(cases, fake_runner)
    assert summary["pass_count"] == 1
    assert summary["total"] == 2
    assert summary["pass_rate_pct"] == 50.0
    assert summary["hallucinations"] == 1
    assert summary["total_cost_usd"] == pytest.approx(0.003)


def test_app_and_eval_run_offline_smoke(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["app.py", "--query", "What is the free-tier API rate limit?", "--format", "json"],
    )
    milestone_app.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "grounded_with_citation"
    assert payload["citations"]

    milestone_eval.run(live=False)
    eval_out = capsys.readouterr().out
    assert "Scorecard: 4/4 passed (100.0%)" in eval_out
