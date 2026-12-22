"""Tests for the Phase 3 single code reviewer agent and Draft creation."""

import hashlib
import hmac
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.agents.code_reviewer import (
    REVIEWER_SYSTEM_PROMPT,
    CodeReviewResult,
    ReviewFinding,
    format_review_markdown,
    review_diff_chunks,
)
from app.db.models import Draft, DraftStatus, Run
from tests.conftest import TEST_WEBHOOK_SECRET


def _sign_payload(body: bytes, secret: str = TEST_WEBHOOK_SECRET) -> str:
    mac = hmac.new(secret.encode("utf-8"), msg=body, digestmod=hashlib.sha256)
    return f"sha256={mac.hexdigest()}"


def test_reviewer_prompt_contains_grounding_rules() -> None:
    prompt_lower = REVIEWER_SYSTEM_PROMPT.lower()
    assert "only report issues" in prompt_lower
    assert "never invent or guess line numbers" in prompt_lower
    assert "no issues found" in prompt_lower


def test_review_empty_chunks_returns_no_issues_found() -> None:
    result = review_diff_chunks([])
    assert result.findings == []
    assert result.summary == "no issues found"
    assert format_review_markdown(result) == "no issues found"


def test_review_diff_chunks_returns_structured_findings() -> None:
    expected = CodeReviewResult(
        findings=[
            ReviewFinding(
                file="app/auth.py",
                line=12,
                severity="high",
                category="security",
                explanation="Comparing password hashes with == leaks timing.",
                suggestion="Use hmac.compare_digest instead.",
            )
        ],
        summary="Found 1 security issue.",
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(parsed=expected, text=None)

    result = review_diff_chunks(
        ["diff --git a/app/auth.py b/app/auth.py\n+if hash_a == hash_b:"],
        pr_title="Add login check",
        client=mock_client,
        model="gemini-2.5-flash",
    )

    assert len(result.findings) == 1
    assert result.findings[0].category == "security"
    assert result.findings[0].line == 12

    md = format_review_markdown(result)
    assert "[HIGH | security]" in md
    assert "`app/auth.py` (line 12)" in md


def test_webhook_pr_opened_creates_pending_draft(
    client: TestClient,
    db_session: Session,
) -> None:
    sample_diff = """diff --git a/app/calc.py b/app/calc.py
--- a/app/calc.py
+++ b/app/calc.py
@@ -1,2 +1,3 @@
 def divide(a, b):
+    # TODO: check zero
     return a / b
"""
    mock_review = CodeReviewResult(
        findings=[
            ReviewFinding(
                file="app/calc.py",
                line=3,
                severity="medium",
                category="bug",
                explanation="Division by zero is not handled.",
                suggestion="Raise ValueError when b == 0.",
            )
        ],
        summary="Found 1 issue(s) across 1 diff chunk(s).",
    )

    payload = {
        "action": "opened",
        "number": 9,
        "repository": {"full_name": "octocat/hello-world"},
        "pull_request": {
            "number": 9,
            "title": "Add divide helper",
            "body": "Simple math helper",
        },
    }
    body = json.dumps(payload).encode("utf-8")

    with (
        patch("app.tools.github_tools.GitHubTools.get_pr_diff", return_value=sample_diff),
        patch("app.tools.github_tools.GitHubTools.get_file_content", return_value=None),
        patch("app.agents.code_reviewer.review_diff_chunks", return_value=mock_review),
    ):
        response = client.post(
            "/webhook/github",
            content=body,
            headers={
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "deliv-phase3",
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
    assert drafts[0].status == DraftStatus.PENDING.value
    assert drafts[0].draft_type == "pr_review"
    assert "Division by zero is not handled." in drafts[0].content
    assert drafts[0].findings_json is not None
