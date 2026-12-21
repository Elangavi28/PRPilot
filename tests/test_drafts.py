"""Tests for Phase 5 /drafts approval API and Feedback persistence."""

import json
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.db.models import Draft, DraftStatus, Feedback, Run


def _seed_draft(
    db_session: Session,
    draft_type: str = "pr_review",
    content: str = "Initial review comment",
    suggested_labels: list[str] | None = None,
) -> Draft:
    run = Run(
        event_type="pull_request" if draft_type == "pr_review" else "issues",
        repo="octocat/hello-world",
        item_number=42,
        status="awaiting_approval",
    )
    db_session.add(run)
    db_session.flush()

    draft = Draft(
        run_id=run.id,
        draft_type=draft_type,
        content=content,
        suggested_labels=json.dumps(suggested_labels) if suggested_labels is not None else None,
        findings_json=json.dumps([]) if draft_type == "pr_review" else None,
        status=DraftStatus.PENDING.value,
    )
    db_session.add(draft)
    db_session.commit()
    db_session.refresh(draft)
    return draft


def test_list_and_get_drafts(client: TestClient, db_session: Session) -> None:
    draft = _seed_draft(db_session)

    list_resp = client.get("/drafts", params={"status": "pending"})
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert len(items) == 1
    assert items[0]["id"] == draft.id
    assert items[0]["repo"] == "octocat/hello-world"

    detail_resp = client.get(f"/drafts/{draft.id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["content"] == "Initial review comment"

    missing_resp = client.get("/drafts/9999")
    assert missing_resp.status_code == 404


def test_approve_pr_draft_posts_comment_and_saves_edited_feedback(
    client: TestClient,
    db_session: Session,
) -> None:
    draft = _seed_draft(db_session, draft_type="pr_review", content="Original AI comment")

    with patch(
        "app.api.drafts.GitHubTools.post_pr_comment",
        return_value={"id": 555, "url": "https://github.com/o/r/pull/42#issuecomment-555"},
    ) as mock_post:
        resp = client.post(
            f"/drafts/{draft.id}/approve",
            json={
                "edited_content": "Human-edited review comment",
                "reviewer_note": "Softened tone",
            },
        )

    assert resp.status_code == 200
    assert resp.json()["status"] == "posted"
    mock_post.assert_called_once_with("octocat/hello-world", 42, "Human-edited review comment")

    db_session.expire_all()
    updated = db_session.get(Draft, draft.id)
    assert updated is not None
    assert updated.status == DraftStatus.POSTED.value
    assert updated.content == "Human-edited review comment"

    feedbacks = db_session.query(Feedback).filter(Feedback.draft_id == draft.id).all()
    assert len(feedbacks) == 1
    assert feedbacks[0].decision == "approved"
    assert feedbacks[0].edited_content == "Human-edited review comment"
    assert feedbacks[0].reviewer_note == "Softened tone"


def test_approve_issue_draft_posts_comment_and_adds_labels(
    client: TestClient,
    db_session: Session,
) -> None:
    draft = _seed_draft(
        db_session,
        draft_type="issue_triage",
        content="Triage summary",
        suggested_labels=["bug", "P1"],
    )

    with (
        patch(
            "app.api.drafts.GitHubTools.post_pr_comment",
            return_value={"id": 777, "url": "https://github.com/o/r/issues/42#issuecomment-777"},
        ) as mock_post,
        patch(
            "app.api.drafts.GitHubTools.add_labels",
            return_value=["bug", "P1"],
        ) as mock_labels,
    ):
        resp = client.post(f"/drafts/{draft.id}/approve", json={})

    assert resp.status_code == 200
    assert resp.json()["applied_labels"] == ["bug", "P1"]
    mock_post.assert_called_once_with("octocat/hello-world", 42, "Triage summary")
    mock_labels.assert_called_once_with("octocat/hello-world", 42, ["bug", "P1"])


def test_reject_draft_does_not_post_and_prevents_double_action(
    client: TestClient,
    db_session: Session,
) -> None:
    draft = _seed_draft(db_session)

    with patch("app.api.drafts.GitHubTools.post_pr_comment") as mock_post:
        resp = client.post(
            f"/drafts/{draft.id}/reject",
            json={"reviewer_note": "False positive"},
        )

    assert resp.status_code == 200
    assert resp.json()["status"] == "rejected"
    mock_post.assert_not_called()

    db_session.expire_all()
    updated = db_session.get(Draft, draft.id)
    assert updated is not None
    assert updated.status == DraftStatus.REJECTED.value

    second_resp = client.post(f"/drafts/{draft.id}/approve", json={})
    assert second_resp.status_code == 400
