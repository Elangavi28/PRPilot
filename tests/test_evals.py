"""Tests for Phase 7 evaluation dataset, scoring, tracing, and dashboard metrics."""

from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.agents.code_reviewer import CodeReviewResult, ReviewFinding
from app.evals.run_evals import evaluate_dataset, format_eval_table, load_dataset
from app.observability.tracing import trace_node
from tests.test_drafts import _seed_draft


def test_eval_dataset_has_10_prs_and_evaluates_metrics() -> None:
    dataset = load_dataset()
    assert len(dataset) == 10

    def fake_reviewer(chunks: list[str], title: str) -> CodeReviewResult:
        text = "\n".join(chunks)
        if "eval(" in text:
            return CodeReviewResult(
                findings=[
                    ReviewFinding(
                        file="app/calc.py",
                        line=2,
                        severity="critical",
                        category="security",
                        explanation="eval() RCE",
                        suggestion="Remove eval()",
                    ),
                    # Intentional false positive to test FP + precision math
                    ReviewFinding(
                        file="app/calc.py",
                        line=1,
                        severity="low",
                        category="style",
                        explanation="Extra note",
                        suggestion="Rename",
                    ),
                ],
                summary="Found issues",
            )
        return CodeReviewResult(findings=[], summary="no issues found")

    rows = evaluate_dataset(dataset, reviewer_fn=fake_reviewer)
    assert len(rows) == 10

    pr_02 = next(r for r in rows if r.pr_id == "pr_02_eval_rce")
    assert pr_02.true_positives == 1
    assert pr_02.false_positives == 1
    assert pr_02.precision == 0.5
    assert pr_02.recall == 1.0

    table = format_eval_table(rows)
    assert "TOTAL" in table
    assert "Precision" in table


def test_trace_node_records_latency_even_when_tracing_disabled() -> None:
    with trace_node("test_node", run_id=1) as span:
        span.record_tokens(input_tokens=120, output_tokens=30)

    assert span.latency_ms >= 0.0
    assert span.input_tokens == 120
    assert span.output_tokens == 30


def test_draft_metrics_reports_approval_and_edit_rates(
    client: TestClient,
    db_session: Session,
) -> None:
    d1 = _seed_draft(db_session, content="Draft 1")
    d2 = _seed_draft(db_session, content="Draft 2")
    d3 = _seed_draft(db_session, content="Draft 3")
    _seed_draft(db_session, content="Draft 4 pending")

    with patch(
        "app.api.drafts.GitHubTools.post_pr_comment",
        return_value={"id": 1, "url": "https://example.com"},
    ):
        # Approve d1 without edits
        client.post(f"/drafts/{d1.id}/approve", json={})
        # Approve d2 WITH edits
        client.post(f"/drafts/{d2.id}/approve", json={"edited_content": "Edited Draft 2"})

    # Reject d3
    client.post(f"/drafts/{d3.id}/reject", json={})

    resp = client.get("/drafts/metrics")
    assert resp.status_code == 200
    data = resp.json()

    assert data["total_drafts"] == 4
    assert data["pending_count"] == 1
    assert data["posted_count"] == 2
    assert data["rejected_count"] == 1
    assert data["reviewed_count"] == 3
    # 2 approved / 3 reviewed = 0.6667
    assert data["approval_rate"] == 0.6667
    # 1 edited / 2 approved = 0.5
    assert data["edit_rate"] == 0.5


def test_dry_run_reviewer_achieves_high_precision_and_recall() -> None:
    from app.evals.run_evals import _dry_run_reviewer

    dataset = load_dataset()
    rows = evaluate_dataset(dataset, reviewer_fn=_dry_run_reviewer)
    total_tp = sum(r.true_positives for r in rows)
    total_fp = sum(r.false_positives for r in rows)
    total_exp = sum(r.expected_count for r in rows)

    assert total_fp == 0
    assert total_tp == total_exp
