"""Tests for the Phase 4 multi-agent LangGraph workflow."""

import hashlib
import hmac
import json
from unittest.mock import patch

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.orm import Session

from app.agents.code_reviewer import CodeReviewResult, ReviewFinding
from app.agents.graph import build_workflow, run_workflow_until_approval
from app.agents.issue_triager import IssueTriageResult
from app.agents.state import AgentState
from app.db.models import Draft, DraftStatus, Run
from tests.conftest import TEST_WEBHOOK_SECRET


def _sign_payload(body: bytes, secret: str = TEST_WEBHOOK_SECRET) -> str:
    mac = hmac.new(secret.encode("utf-8"), msg=body, digestmod=hashlib.sha256)
    return f"sha256={mac.hexdigest()}"


def test_pr_flow_stops_at_human_approval_and_resumes() -> None:
    sample_diff = """diff --git a/app/api.py b/app/api.py
--- a/app/api.py
+++ b/app/api.py
@@ -1,2 +1,3 @@
 def handler():
+    eval(user_input)
     return "ok"
"""
    mock_review = CodeReviewResult(
        findings=[
            ReviewFinding(
                file="app/api.py",
                line=2,
                severity="critical",
                category="security",
                explanation="eval() allows arbitrary code execution.",
                suggestion="Avoid eval() and parse input safely.",
            )
        ],
        summary="Found 1 critical security issue.",
    )
    checkpointer = MemorySaver()
    initial_state: AgentState = {
        "run_id": 101,
        "event_type": "pull_request",
        "repo": "octocat/hello-world",
        "pr_number": 5,
        "title": "Add handler",
        "body": "",
    }

    with (
        patch("app.tools.github_tools.GitHubTools.get_pr_diff", return_value=sample_diff),
        patch("app.tools.github_tools.GitHubTools.get_file_content", return_value=None),
        patch("app.agents.code_reviewer.review_diff_chunks", return_value=mock_review),
    ):
        state, next_nodes = run_workflow_until_approval(
            initial_state, thread_id="run-101", checkpointer=checkpointer
        )

    assert next_nodes == ("human_approval",)
    assert len(state["findings"]) == 1
    assert "eval() allows arbitrary code execution." in state["summary"]

    # Resume after approval
    graph = build_workflow(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "run-101"}}
    graph.update_state(config, {"approved": True})
    resumed = graph.invoke(None, config=config)
    assert resumed["approved"] is True
    assert graph.get_state(config).next == ()


def test_issue_flow_stops_at_human_approval() -> None:
    mock_triage = IssueTriageResult(
        suggested_labels=["bug"],
        priority="P1",
        possible_duplicates=[3],
        rationale="Matches login crash reported in #3.",
    )
    checkpointer = MemorySaver()
    initial_state: AgentState = {
        "run_id": 102,
        "event_type": "issues",
        "repo": "octocat/hello-world",
        "issue_number": 14,
        "title": "Crash on login",
        "body": "500 error when submitting empty password",
    }

    with (
        patch("app.tools.github_tools.GitHubTools.list_repo_labels", return_value=["bug", "docs"]),
        patch(
            "app.tools.github_tools.GitHubTools.list_open_issues",
            return_value=[{"number": 3, "title": "Login 500 error", "labels": ["bug"]}],
        ),
        patch("app.agents.issue_triager.triage_issue", return_value=mock_triage),
    ):
        state, next_nodes = run_workflow_until_approval(
            initial_state, thread_id="run-102", checkpointer=checkpointer
        )

    assert next_nodes == ("human_approval",)
    assert state["labels"] == ["bug"]
    assert state["priority"] == "P1"
    assert state["possible_duplicates"] == [3]
    assert "PRPilot Issue Triage" in state["summary"]


def test_graceful_error_handling_with_retries() -> None:
    checkpointer = MemorySaver()
    initial_state: AgentState = {
        "run_id": 103,
        "event_type": "pull_request",
        "repo": "octocat/hello-world",
        "pr_number": 99,
    }

    with (
        patch(
            "app.tools.github_tools.GitHubTools.get_pr_diff",
            side_effect=RuntimeError("GitHub 503"),
        ) as mock_diff,
        patch("app.agents.pr_planner.time.sleep"),
    ):
        state, next_nodes = run_workflow_until_approval(
            initial_state, thread_id="run-103", checkpointer=checkpointer
        )

    # 1 initial attempt + 2 retries = 3 calls
    assert mock_diff.call_count == 3
    assert next_nodes == ("human_approval",)
    assert any("pr_planner failed" in err for err in state["errors"])
    assert "Warnings during run" in state["summary"]


def test_webhook_issue_opened_creates_pending_triage_draft(
    client: TestClient,
    db_session: Session,
) -> None:
    mock_triage = IssueTriageResult(
        suggested_labels=["enhancement"],
        priority="P2",
        possible_duplicates=[],
        rationale="Feature request for dark mode.",
    )
    payload = {
        "action": "opened",
        "issue": {
            "number": 21,
            "title": "Add dark mode",
            "body": "Please support dark theme.",
        },
        "repository": {"full_name": "octocat/hello-world"},
    }
    body = json.dumps(payload).encode("utf-8")

    with (
        patch(
            "app.tools.github_tools.GitHubTools.list_repo_labels",
            return_value=["enhancement", "bug"],
        ),
        patch("app.tools.github_tools.GitHubTools.list_open_issues", return_value=[]),
        patch("app.agents.issue_triager.triage_issue", return_value=mock_triage),
    ):
        response = client.post(
            "/webhook/github",
            content=body,
            headers={
                "X-GitHub-Event": "issues",
                "X-Hub-Signature-256": _sign_payload(body),
                "Content-Type": "application/json",
            },
        )

    assert response.status_code == 200
    run_id = response.json()["run_id"]

    db_session.expire_all()
    run = db_session.get(Run, run_id)
    assert run is not None
    assert run.status == "awaiting_approval"

    drafts = db_session.query(Draft).filter(Draft.run_id == run_id).all()
    assert len(drafts) == 1
    assert drafts[0].draft_type == "issue_triage"
    assert drafts[0].status == DraftStatus.PENDING.value
    assert json.loads(drafts[0].suggested_labels or "[]") == ["enhancement"]
