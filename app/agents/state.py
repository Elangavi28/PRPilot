"""Shared LangGraph state definition for PRPilot workflows."""

from typing import Any, Literal, TypedDict


class AgentState(TypedDict, total=False):
    """State passed between nodes in the PRPilot LangGraph workflow."""

    run_id: int
    event_type: Literal["pull_request", "issues"]
    repo: str
    pr_number: int | None
    issue_number: int | None
    title: str
    body: str
    diff_chunks: list[str]
    planned_checks: list[str]
    guidelines: list[str]
    findings: list[dict[str, Any]]
    labels: list[str]
    priority: str
    possible_duplicates: list[int]
    summary: str
    approved: bool
    errors: list[str]
