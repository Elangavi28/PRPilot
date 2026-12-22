"""GitHub webhook endpoint with HMAC-SHA256 signature verification."""

import hashlib
import hmac
import json
import logging
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request, status
from sqlalchemy.orm import Session, sessionmaker

from app.agents.graph import run_workflow_until_approval
from app.agents.state import AgentState
from app.config import Settings, get_settings
from app.db.models import Draft, DraftStatus, Run
from app.db.session import get_db, get_session_factory
from app.guardrails.policies import redact_exception, redact_secrets

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/webhook", tags=["webhook"])

PR_REVIEW_ACTIONS = {"opened", "reopened", "synchronize"}
ISSUE_TRIAGE_ACTIONS = {"opened", "reopened"}


def verify_github_signature(payload_body: bytes, secret: str, signature_header: str | None) -> bool:
    """Verify the X-Hub-Signature-256 header against the raw request body."""
    if not signature_header or not signature_header.startswith("sha256="):
        return False

    mac = hmac.new(secret.encode("utf-8"), msg=payload_body, digestmod=hashlib.sha256)
    expected_signature = f"sha256={mac.hexdigest()}"
    return hmac.compare_digest(expected_signature, signature_header)


def run_workflow_task(
    run_id: int,
    initial_state: AgentState,
    session_factory: sessionmaker,
) -> None:
    """Execute the LangGraph workflow up to the approval interrupt and save a pending Draft."""
    db: Session = session_factory()
    try:
        run = db.get(Run, run_id)
        if run is None:
            return
        run.status = "running"
        db.commit()

        final_state, next_nodes = run_workflow_until_approval(
            initial_state=initial_state,
            thread_id=f"run-{run_id}",
        )

        event_type = initial_state["event_type"]
        draft_type = "pr_review" if event_type == "pull_request" else "issue_triage"
        findings = final_state.get("findings") or []
        labels = final_state.get("labels") or []

        draft = Draft(
            run_id=run_id,
            draft_type=draft_type,
            content=final_state.get("summary") or "",
            suggested_labels=json.dumps(labels) if event_type == "issues" else None,
            findings_json=json.dumps(findings) if event_type == "pull_request" else None,
            status=DraftStatus.PENDING.value,
        )
        db.add(draft)

        errors = final_state.get("errors") or []
        if errors:
            run.error_message = "; ".join(redact_secrets(str(err)) for err in errors)
        run.status = "awaiting_approval" if "human_approval" in next_nodes else "completed"
        db.commit()
        logger.info(
            "Created pending %s Draft %d for Run %d (next=%s)",
            draft_type,
            draft.id,
            run_id,
            next_nodes,
        )
    except Exception as exc:
        safe_err = redact_exception(exc)
        logger.exception("Workflow task failed for Run %d: %s", run_id, safe_err)
        db.rollback()
        run = db.get(Run, run_id)
        if run is not None:
            run.status = "failed"
            run.error_message = safe_err
            db.commit()
    finally:
        db.close()


@router.post("/github")
async def github_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_github_event: str = Header(..., alias="X-GitHub-Event"),
    x_hub_signature_256: str | None = Header(default=None, alias="X-Hub-Signature-256"),
    x_github_delivery: str | None = Header(default=None, alias="X-GitHub-Delivery"),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
    session_factory: sessionmaker = Depends(get_session_factory),
) -> dict[str, Any]:
    """Receive and verify GitHub webhook events."""
    if not settings.github_webhook_secret:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="GITHUB_WEBHOOK_SECRET is not configured",
        )

    body = await request.body()
    if not verify_github_signature(body, settings.github_webhook_secret, x_hub_signature_256):
        logger.warning(
            "Rejected GitHub webhook with invalid signature (event=%s, delivery=%s)",
            x_github_event,
            x_github_delivery,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid webhook signature",
        )

    payload = json.loads(body.decode("utf-8"))
    logger.info(
        "Verified GitHub webhook received (event=%s, action=%s, delivery=%s)",
        x_github_event,
        payload.get("action"),
        x_github_delivery,
    )

    if x_github_event == "ping":
        return {"status": "ok", "event": "ping"}

    if x_github_event not in ("pull_request", "issues"):
        return {"status": "ignored", "event": x_github_event}

    repo = payload.get("repository", {}).get("full_name", "unknown/unknown")
    action = payload.get("action", "")
    item_number = (
        payload.get("number")
        or payload.get("pull_request", {}).get("number")
        or payload.get("issue", {}).get("number")
        or 0
    )

    run = Run(
        event_type=x_github_event,
        repo=repo,
        item_number=int(item_number),
        delivery_id=x_github_delivery,
        status="received",
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    if x_github_event == "pull_request" and action in PR_REVIEW_ACTIONS:
        pr_data = payload.get("pull_request", {})
        initial_state: AgentState = {
            "run_id": run.id,
            "event_type": "pull_request",
            "repo": repo,
            "pr_number": run.item_number,
            "title": pr_data.get("title", ""),
            "body": pr_data.get("body") or "",
        }
        background_tasks.add_task(run_workflow_task, run.id, initial_state, session_factory)
    elif x_github_event == "issues" and action in ISSUE_TRIAGE_ACTIONS:
        issue_data = payload.get("issue", {})
        initial_state = {
            "run_id": run.id,
            "event_type": "issues",
            "repo": repo,
            "issue_number": run.item_number,
            "title": issue_data.get("title", ""),
            "body": issue_data.get("body") or "",
        }
        background_tasks.add_task(run_workflow_task, run.id, initial_state, session_factory)

    return {
        "status": "accepted",
        "event": x_github_event,
        "action": action,
        "repo": repo,
        "item_number": run.item_number,
        "run_id": run.id,
    }
