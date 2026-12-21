"""LangGraph multi-agent workflow with checkpointing and human-in-the-loop interrupt."""

import sqlite3
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from app.agents.code_reviewer import code_reviewer_node
from app.agents.issue_triager import issue_triager_node
from app.agents.pr_planner import pr_planner_node
from app.agents.router import route_event, router_node
from app.agents.state import AgentState
from app.agents.summarizer import summarizer_node


def human_approval_node(state: AgentState) -> dict[str, Any]:
    """Gate node reached only after human approval resumes the checkpointed run."""
    return {"approved": bool(state.get("approved", False))}


def get_sqlite_checkpointer(db_path: str = "prpilot_checkpoints.db") -> SqliteSaver:
    """Create a persistent SQLite checkpointer for resumable LangGraph runs."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)


def build_workflow(checkpointer: BaseCheckpointSaver | None = None):
    """Build and compile the PRPilot multi-agent LangGraph workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("pr_planner", pr_planner_node)
    graph.add_node("code_reviewer", code_reviewer_node)
    graph.add_node("issue_triager", issue_triager_node)
    graph.add_node("summarizer", summarizer_node)
    graph.add_node("human_approval", human_approval_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_event,
        {
            "pr_planner": "pr_planner",
            "issue_triager": "issue_triager",
            "summarizer": "summarizer",
        },
    )
    graph.add_edge("pr_planner", "code_reviewer")
    graph.add_edge("code_reviewer", "summarizer")
    graph.add_edge("issue_triager", "summarizer")
    graph.add_edge("summarizer", "human_approval")
    graph.add_edge("human_approval", END)

    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_approval"],
    )


def run_workflow_until_approval(
    initial_state: AgentState,
    thread_id: str,
    checkpointer: BaseCheckpointSaver | None = None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Run the graph until it pauses at the human_approval interrupt.

    Returns (final_state_values, next_nodes).
    """
    active_checkpointer = checkpointer or get_sqlite_checkpointer()
    app_graph = build_workflow(checkpointer=active_checkpointer)
    config = {"configurable": {"thread_id": thread_id}}

    app_graph.invoke(initial_state, config=config)
    snapshot = app_graph.get_state(config)
    return dict(snapshot.values), tuple(snapshot.next)
