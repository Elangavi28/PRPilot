"""REST API endpoints for listing, inspecting, approving, and rejecting drafts."""

import json
import logging
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db.models import Draft, DraftStatus, Feedback, Run
from app.db.session import get_db
from app.guardrails.policies import redact_exception, redact_secrets
from app.tools.github_tools import GitHubTools

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/drafts", tags=["drafts"])


class DraftSummary(BaseModel):
    """Summary representation of a draft for list views."""

    id: int
    run_id: int
    draft_type: str
    status: str
    repo: str
    item_number: int
    event_type: str
    created_at: datetime


class DraftDetail(DraftSummary):
    """Full draft detail including content, structured findings, and suggested labels."""

    content: str
    suggested_labels: list[str]
    findings: list[dict[str, Any]]
    error_message: str | None = None


class ApproveRequest(BaseModel):
    """Optional edits and notes submitted when approving a draft."""

    edited_content: str | None = None
    labels: list[str] | None = None
    reviewer_note: str | None = None


class RejectRequest(BaseModel):
    """Optional feedback submitted when rejecting a draft."""

    edited_content: str | None = None
    reviewer_note: str | None = None


def _to_summary(draft: Draft, run: Run) -> DraftSummary:
    return DraftSummary(
        id=draft.id,
        run_id=draft.run_id,
        draft_type=draft.draft_type,
        status=draft.status,
        repo=run.repo,
        item_number=run.item_number,
        event_type=run.event_type,
        created_at=draft.created_at,
    )


def _get_draft_and_run(db: Session, draft_id: int) -> tuple[Draft, Run]:
    draft = db.get(Draft, draft_id)
    if draft is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Draft not found")
    run = db.get(Run, draft.run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Associated run not found",
        )
    return draft, run


@router.get("", response_model=list[DraftSummary])
def list_drafts(
    status_filter: str | None = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
) -> list[DraftSummary]:
    """List drafts, optionally filtered by status (e.g. pending, posted, rejected)."""
    query = db.query(Draft, Run).join(Run, Draft.run_id == Run.id)
    if status_filter and status_filter != "all":
        query = query.filter(Draft.status == status_filter)
    rows = query.order_by(Draft.id.desc()).all()
    return [_to_summary(draft, run) for draft, run in rows]


@router.get("/metrics")
def get_draft_metrics(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return approval rate, edit rate, and queue counts for the dashboard."""
    total_drafts = db.query(Draft).count()
    pending_count = db.query(Draft).filter(Draft.status == DraftStatus.PENDING.value).count()
    posted_count = db.query(Draft).filter(Draft.status == DraftStatus.POSTED.value).count()
    rejected_count = db.query(Draft).filter(Draft.status == DraftStatus.REJECTED.value).count()

    approved_feedbacks = db.query(Feedback).filter(Feedback.decision == "approved").all()
    rejected_feedback_count = db.query(Feedback).filter(Feedback.decision == "rejected").count()

    approved_count = len(approved_feedbacks)
    reviewed_count = approved_count + rejected_feedback_count
    edited_count = sum(1 for fb in approved_feedbacks if fb.edited_content is not None)

    approval_rate = round(approved_count / reviewed_count, 4) if reviewed_count > 0 else 0.0
    edit_rate = round(edited_count / approved_count, 4) if approved_count > 0 else 0.0

    return {
        "total_drafts": total_drafts,
        "pending_count": pending_count,
        "posted_count": posted_count,
        "rejected_count": rejected_count,
        "reviewed_count": reviewed_count,
        "approval_rate": approval_rate,
        "edit_rate": edit_rate,
    }


@router.get("/{draft_id}", response_model=DraftDetail)
def get_draft(draft_id: int, db: Session = Depends(get_db)) -> DraftDetail:
    """Return full details for a single draft."""
    draft, run = _get_draft_and_run(db, draft_id)
    return DraftDetail(
        id=draft.id,
        run_id=draft.run_id,
        draft_type=draft.draft_type,
        status=draft.status,
        repo=run.repo,
        item_number=run.item_number,
        event_type=run.event_type,
        created_at=draft.created_at,
        content=draft.content,
        suggested_labels=json.loads(draft.suggested_labels or "[]"),
        findings=json.loads(draft.findings_json or "[]"),
        error_message=run.error_message,
    )


@router.get("/{draft_id}/diff")
def get_draft_diff(draft_id: int, db: Session = Depends(get_db)) -> dict[str, str]:
    """Fetch the PR diff for a pr_review draft (read-only)."""
    draft, run = _get_draft_and_run(db, draft_id)
    if draft.draft_type != "pr_review":
        return {"diff": ""}
    try:
        gh = GitHubTools(allow_writes=False)
        return {"diff": redact_secrets(gh.get_pr_diff(run.repo, run.item_number))}
    except Exception as exc:
        safe_err = redact_exception(exc)
        logger.warning("Could not fetch diff for draft %d: %s", draft_id, safe_err)
        return {"diff": f"(Unable to fetch diff from GitHub: {safe_err})"}


@router.post("/{draft_id}/approve")
def approve_draft(
    draft_id: int,
    payload: ApproveRequest | None = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Approve a pending draft, post it to GitHub, and record human feedback."""
    draft, run = _get_draft_and_run(db, draft_id)
    if draft.status != DraftStatus.PENDING.value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Draft is already '{draft.status}' and cannot be approved.",
        )

    body = payload or ApproveRequest()
    final_content = (
        body.edited_content.strip()
        if body.edited_content is not None and body.edited_content.strip()
        else draft.content
    )
    was_edited = body.edited_content is not None and body.edited_content != draft.content

    gh = GitHubTools(allow_writes=True)
    comment_result = gh.post_pr_comment(run.repo, run.item_number, final_content)

    applied_labels: list[str] = []
    if draft.draft_type == "issue_triage":
        labels_to_apply = (
            body.labels
            if body.labels is not None
            else json.loads(draft.suggested_labels or "[]")
        )
        if labels_to_apply:
            applied_labels = gh.add_labels(run.repo, run.item_number, labels_to_apply)

    draft.content = final_content
    draft.status = DraftStatus.POSTED.value
    run.status = "completed"

    feedback = Feedback(
        draft_id=draft.id,
        decision="approved",
        edited_content=body.edited_content if was_edited else None,
        reviewer_note=body.reviewer_note,
    )
    db.add(feedback)
    db.commit()

    return {
        "status": DraftStatus.POSTED.value,
        "draft_id": draft.id,
        "github_comment": comment_result,
        "applied_labels": applied_labels,
    }


@router.post("/{draft_id}/reject")
def reject_draft(
    draft_id: int,
    payload: RejectRequest | None = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Reject a pending draft without posting anything to GitHub."""
    draft, run = _get_draft_and_run(db, draft_id)
    if draft.status != DraftStatus.PENDING.value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Draft is already '{draft.status}' and cannot be rejected.",
        )

    body = payload or RejectRequest()
    draft.status = DraftStatus.REJECTED.value
    run.status = "rejected"

    feedback = Feedback(
        draft_id=draft.id,
        decision="rejected",
        edited_content=body.edited_content,
        reviewer_note=body.reviewer_note,
    )
    db.add(feedback)
    db.commit()

    return {"status": DraftStatus.REJECTED.value, "draft_id": draft.id}
