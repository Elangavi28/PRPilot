"""Tests for /health and /webhook/github endpoints."""

import hashlib
import hmac
import json
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.db.models import Draft, DraftStatus, Feedback, Run
from tests.conftest import TEST_WEBHOOK_SECRET


def _sign_payload(body: bytes, secret: str = TEST_WEBHOOK_SECRET) -> str:
    mac = hmac.new(secret.encode("utf-8"), msg=body, digestmod=hashlib.sha256)
    return f"sha256={mac.hexdigest()}"


def test_health_check(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "env": "test"}


def test_webhook_valid_pull_request_signature(client: TestClient, db_session: Session) -> None:
    payload = {
        "action": "opened",
        "number": 42,
        "repository": {"full_name": "octocat/hello-world"},
        "pull_request": {"number": 42, "title": "Fix bug"},
    }
    body = json.dumps(payload).encode("utf-8")

    with patch("app.api.webhook.run_workflow_task"):
        response = client.post(
            "/webhook/github",
            content=body,
            headers={
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "deliv-123",
                "X-Hub-Signature-256": _sign_payload(body),
                "Content-Type": "application/json",
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "accepted"
    assert data["event"] == "pull_request"
    assert data["repo"] == "octocat/hello-world"
    assert data["item_number"] == 42

    saved_run = db_session.get(Run, data["run_id"])
    assert saved_run is not None
    assert saved_run.event_type == "pull_request"
    assert saved_run.status == "received"


def test_webhook_valid_issues_signature(client: TestClient, db_session: Session) -> None:
    payload = {
        "action": "opened",
        "issue": {"number": 7, "title": "App crashes on login"},
        "repository": {"full_name": "octocat/hello-world"},
    }
    body = json.dumps(payload).encode("utf-8")

    with patch("app.api.webhook.run_workflow_task"):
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
    data = response.json()
    assert data["status"] == "accepted"
    assert data["event"] == "issues"
    assert data["item_number"] == 7

    saved_run = db_session.get(Run, data["run_id"])
    assert saved_run is not None
    assert saved_run.event_type == "issues"


def test_webhook_invalid_signature_returns_401(client: TestClient) -> None:
    body = json.dumps({"action": "opened"}).encode("utf-8")

    response = client.post(
        "/webhook/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-Hub-Signature-256": "sha256=deadbeef",
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid webhook signature"


def test_webhook_missing_signature_returns_401(client: TestClient) -> None:
    body = json.dumps({"action": "opened"}).encode("utf-8")

    response = client.post(
        "/webhook/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 401


def test_webhook_ping_event(client: TestClient) -> None:
    body = json.dumps({"zen": "Keep it logically awesome."}).encode("utf-8")

    response = client.post(
        "/webhook/github",
        content=body,
        headers={
            "X-GitHub-Event": "ping",
            "X-Hub-Signature-256": _sign_payload(body),
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "event": "ping"}


def test_db_models_run_draft_feedback_relationships(db_session: Session) -> None:
    run = Run(event_type="pull_request", repo="octocat/hello-world", item_number=1)
    db_session.add(run)
    db_session.flush()

    draft = Draft(
        run_id=run.id,
        draft_type="pr_review",
        content="Looks good, consider adding a unit test.",
        status=DraftStatus.PENDING.value,
    )
    db_session.add(draft)
    db_session.flush()

    feedback = Feedback(
        draft_id=draft.id,
        decision="approved",
        edited_content="Looks good, please add a unit test.",
    )
    db_session.add(feedback)
    db_session.commit()

    assert len(run.drafts) == 1
    assert run.drafts[0].status == "pending"
    assert len(draft.feedbacks) == 1
    assert draft.feedbacks[0].decision == "approved"
