"""Summarizer node: combines PR review findings or issue triage results into one draft."""

from typing import Any

from app.agents.code_reviewer import CodeReviewResult, ReviewFinding, format_review_markdown
from app.agents.state import AgentState


def summarizer_node(state: AgentState) -> dict[str, Any]:
    """Merge agent outputs into a single markdown draft summary."""
    event_type = state.get("event_type")
    errors = list(state.get("errors") or [])

    if event_type == "pull_request":
        raw_findings = state.get("findings") or []
        findings = [ReviewFinding.model_validate(item) for item in raw_findings]
        if not findings:
            draft_text = "no issues found"
        else:
            result = CodeReviewResult(
                findings=findings,
                summary=state.get("summary") or f"Found {len(findings)} issue(s).",
            )
            draft_text = format_review_markdown(result)
    elif event_type == "issues":
        labels = state.get("labels") or []
        priority = state.get("priority") or "P2"
        duplicates = state.get("possible_duplicates") or []
        rationale = state.get("summary") or "No rationale provided."

        labels_str = ", ".join(f"`{lbl}`" for lbl in labels) if labels else "_none_"
        dups_str = ", ".join(f"#{num}" for num in duplicates) if duplicates else "_none_"
        draft_text = (
            "### PRPilot Issue Triage\n\n"
            f"- **Priority:** {priority}\n"
            f"- **Suggested Labels:** {labels_str}\n"
            f"- **Possible Duplicates:** {dups_str}\n"
            f"- **Rationale:** {rationale}"
        )
    else:
        draft_text = "Unsupported event type."

    if errors:
        error_lines = "\n".join(f"- {err}" for err in errors)
        draft_text = f"{draft_text}\n\n---\n**Warnings during run:**\n{error_lines}"

    return {"summary": draft_text}
