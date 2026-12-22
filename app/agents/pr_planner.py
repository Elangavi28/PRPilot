"""PR planner node: fetches the PR diff, chunks it, and plans review checks."""

import logging
import time
from typing import Any, Callable

from app.agents.state import AgentState
from app.guardrails.policies import (
    DiffTooLargeError,
    RateLimitExceededError,
    check_diff_size,
    redact_exception,
    redact_secrets,
    repo_rate_limiter,
)
from app.observability.tracing import trace_node
from app.tools.diff_utils import chunk_diff
from app.tools.github_tools import GitHubTools
from app.tools.guidelines_rag import guidelines_store

logger = logging.getLogger(__name__)

ALL_CHECKS = ["bug", "security", "performance", "style", "missing-tests"]


def run_with_retries(fn: Callable[[], Any], max_retries: int = 2, delay: float = 0.2) -> Any:
    """Execute a callable up to 1 + max_retries times before raising the last error."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                logger.warning("Attempt %d failed (%s), retrying...", attempt + 1, exc)
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def pr_planner_node(state: AgentState) -> dict[str, Any]:
    """Fetch PR diff, chunk it, and select which review checks apply."""
    repo = state["repo"]
    pr_number = state.get("pr_number")
    errors = list(state.get("errors") or [])

    if not pr_number:
        errors.append("pr_planner: missing pr_number in state")
        return {"diff_chunks": [], "planned_checks": [], "errors": errors}

    with trace_node("pr_planner", run_id=state.get("run_id")):
        try:
            repo_rate_limiter.check_and_record(repo)
            gh = GitHubTools(allow_writes=False)
            raw_diff = run_with_retries(lambda: gh.get_pr_diff(repo, pr_number), max_retries=2)
            check_diff_size(raw_diff)
            safe_diff = redact_secrets(raw_diff)
            chunks = chunk_diff(safe_diff)

            guidelines: list[str] = []
            contributing = gh.get_file_content(repo, "CONTRIBUTING.md")
            if contributing:
                safe_contributing = redact_secrets(contributing)
                guidelines_store.index_text(repo, safe_contributing)
                guidelines = guidelines_store.query(repo, safe_diff[:1000], top_k=3)

            return {
                "diff_chunks": chunks,
                "planned_checks": list(ALL_CHECKS),
                "guidelines": guidelines,
                "errors": errors,
            }
        except (DiffTooLargeError, RateLimitExceededError) as exc:
            safe_err = redact_exception(exc)
            logger.warning("Guardrail blocked %s#%s: %s", repo, pr_number, safe_err)
            errors.append(safe_err)
            return {"diff_chunks": [], "planned_checks": [], "guidelines": [], "errors": errors}
        except Exception as exc:
            safe_err = redact_exception(exc)
            logger.exception("pr_planner failed for %s#%s: %s", repo, pr_number, safe_err)
            errors.append(f"pr_planner failed: {safe_err}")
            return {
                "diff_chunks": [],
                "planned_checks": list(ALL_CHECKS),
                "guidelines": [],
                "errors": errors,
            }
