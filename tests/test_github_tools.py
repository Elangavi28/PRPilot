"""Tests for GitHubTools (MCP primary, PyGithub fallback, and write-access guard)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.tools.github_tools import GitHubTools


def test_write_tools_blocked_when_allow_writes_is_false() -> None:
    tools = GitHubTools(token="fake-token", allow_writes=False, use_mcp=False)

    with pytest.raises(PermissionError, match="human approval flow"):
        tools.post_pr_comment("owner/repo", 1, "Nice PR!")

    with pytest.raises(PermissionError, match="human approval flow"):
        tools.add_labels("owner/repo", 1, ["bug"])


def test_invalid_repo_format_raises_value_error() -> None:
    tools = GitHubTools(token="fake-token", allow_writes=False, use_mcp=False)
    with pytest.raises(ValueError, match="owner/repo"):
        tools.get_pr_diff("invalid-repo-name", 1)


def test_mcp_primary_path_used_when_available() -> None:
    tools = GitHubTools(token="fake-token", allow_writes=False, use_mcp=True)

    with patch.object(tools, "_call_mcp", return_value="diff --git a/x.py b/x.py") as mock_mcp:
        diff = tools.get_pr_diff("octocat/hello-world", 5)

    assert diff == "diff --git a/x.py b/x.py"
    mock_mcp.assert_called_once_with(
        "get_pull_request_diff",
        {"owner": "octocat", "repo": "hello-world", "pull_number": 5},
    )


def test_mcp_failure_falls_back_to_rest_for_pr_diff() -> None:
    tools = GitHubTools(token="fake-token", allow_writes=False, use_mcp=True)
    mock_response = MagicMock()
    mock_response.text = "diff --git a/fallback.py b/fallback.py"
    mock_response.raise_for_status = MagicMock()

    with (
        patch.object(tools, "_call_mcp", side_effect=RuntimeError("npx not found")),
        patch("app.tools.github_tools.httpx.get", return_value=mock_response) as mock_get,
    ):
        diff = tools.get_pr_diff("octocat/hello-world", 12)

    assert diff == "diff --git a/fallback.py b/fallback.py"
    mock_get.assert_called_once()


def test_mcp_failure_falls_back_to_pygithub_for_issue_and_open_issues() -> None:
    tools = GitHubTools(token="fake-token", allow_writes=False, use_mcp=True)

    mock_label = SimpleNamespace(name="bug")
    mock_issue = SimpleNamespace(
        number=10,
        title="Login fails",
        body="Steps to reproduce",
        state="open",
        labels=[mock_label],
        pull_request=None,
    )
    mock_repo = MagicMock()
    mock_repo.get_issue.return_value = mock_issue
    mock_repo.get_issues.return_value = [mock_issue]

    mock_gh = MagicMock()
    mock_gh.get_repo.return_value = mock_repo

    with (
        patch.object(tools, "_call_mcp", side_effect=RuntimeError("MCP offline")),
        patch.object(tools, "_get_pygithub", return_value=mock_gh),
    ):
        issue = tools.get_issue("octocat/hello-world", 10)
        open_issues = tools.list_open_issues("octocat/hello-world", limit=10)

    assert issue == {
        "number": 10,
        "title": "Login fails",
        "body": "Steps to reproduce",
        "state": "open",
        "labels": ["bug"],
    }
    assert open_issues == [{"number": 10, "title": "Login fails", "labels": ["bug"]}]


def test_write_tools_succeed_in_approval_context() -> None:
    tools = GitHubTools(token="fake-token", allow_writes=True, use_mcp=False)

    mock_comment = SimpleNamespace(
        id=99,
        html_url="https://github.com/o/r/pull/1#issuecomment-99",
        body="LGTM",
    )
    mock_issue = MagicMock()
    mock_issue.create_comment.return_value = mock_comment
    mock_issue.labels = [SimpleNamespace(name="bug"), SimpleNamespace(name="high-priority")]

    mock_repo = MagicMock()
    mock_repo.get_issue.return_value = mock_issue
    mock_gh = MagicMock()
    mock_gh.get_repo.return_value = mock_repo

    with patch.object(tools, "_get_pygithub", return_value=mock_gh):
        posted = tools.post_pr_comment("octocat/hello-world", 1, "LGTM")
        labels = tools.add_labels("octocat/hello-world", 1, ["bug", "high-priority"])

    assert posted["id"] == 99
    assert posted["body"] == "LGTM"
    assert labels == ["bug", "high-priority"]
