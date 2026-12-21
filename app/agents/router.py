"""Router node that directs GitHub events to the PR or Issue workflow."""

from typing import Any, Literal

from app.agents.state import AgentState


def router_node(state: AgentState) -> dict[str, Any]:
    """Validate incoming event type and initialize error tracking."""
    errors = list(state.get("errors") or [])
    event_type = state.get("event_type", "")
    if event_type not in ("pull_request", "issues"):
        errors.append(f"Unsupported event_type: {event_type!r}")
    return {"errors": errors}


def route_event(state: AgentState) -> Literal["pr_planner", "issue_triager", "summarizer"]:
    """Conditional edge function: route to PR flow, Issue flow, or summarizer on error."""
    event_type = state.get("event_type")
    if event_type == "pull_request":
        return "pr_planner"
    if event_type == "issues":
        return "issue_triager"
    return "summarizer"
