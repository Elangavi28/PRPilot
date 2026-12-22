"""GitHub access layer using the official GitHub MCP server with PyGithub fallback.

Read-only tools run freely for agents. Write tools (post_pr_comment, add_labels)
require ``allow_writes=True``, which is only enabled in the human approval flow.
"""

import asyncio
import concurrent.futures
import json
import logging
import os
from typing import Any

import httpx
from github import Auth, Github, GithubRetry
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.config import get_settings
from app.guardrails.policies import validate_github_action

logger = logging.getLogger(__name__)


def _run_async(coro: Any) -> Any:
    """Run an async coroutine safely from both sync scripts and running event loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class GitHubTools:
    """Unified GitHub interface backed by MCP with automatic PyGithub fallback."""

    def __init__(
        self,
        token: str | None = None,
        allow_writes: bool = False,
        use_mcp: bool | None = None,
        mcp_command: str | None = None,
        mcp_args: list[str] | None = None,
    ) -> None:
        settings = get_settings()
        self.token = token if token is not None else settings.github_token
        self.allow_writes = allow_writes
        self.use_mcp = settings.github_mcp_enabled if use_mcp is None else use_mcp
        self.mcp_command = mcp_command or settings.github_mcp_command
        self.mcp_args = mcp_args or ["-y", "@modelcontextprotocol/server-github"]
        self._gh_client: Github | None = None

    def _get_pygithub(self) -> Github:
        if self._gh_client is None:
            auth = Auth.Token(self.token) if self.token else None
            self._gh_client = Github(
                auth=auth,
                timeout=15,
                retry=GithubRetry(total=2, max_rate_limit_wait=5.0),
            )
        return self._gh_client

    @staticmethod
    def _split_repo(repo: str) -> tuple[str, str]:
        parts = repo.strip("/").split("/")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Invalid repository format '{repo}'. Expected 'owner/repo'.")
        return parts[0], parts[1]

    def _require_write_access(self, action_name: str) -> None:
        if not self.allow_writes:
            raise PermissionError(
                f"Write tool '{action_name}' is blocked: "
                "write actions may only be called from the human approval flow."
            )

    async def _call_mcp_async(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        env = os.environ.copy()
        if self.token:
            env["GITHUB_PERSONAL_ACCESS_TOKEN"] = self.token

        server_params = StdioServerParameters(
            command=self.mcp_command,
            args=self.mcp_args,
            env=env,
        )
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)

        if getattr(result, "isError", False):
            raise RuntimeError(f"MCP tool '{tool_name}' returned an error: {result.content}")

        texts = [
            getattr(item, "text", str(item))
            for item in getattr(result, "content", [])
            if getattr(item, "text", None) is not None
        ]
        combined = "\n".join(texts).strip()
        if not combined:
            return None
        try:
            return json.loads(combined)
        except json.JSONDecodeError:
            return combined

    def _call_mcp(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        return _run_async(self._call_mcp_async(tool_name, arguments))

    # ------------------------------------------------------------------
    # Read-only tools (safe for agents)
    # ------------------------------------------------------------------

    def get_pr_diff(self, repo: str, pr_number: int) -> str:
        """Fetch the raw unified diff for a Pull Request."""
        owner, name = self._split_repo(repo)
        if self.use_mcp:
            try:
                result = self._call_mcp(
                    "get_pull_request_diff",
                    {"owner": owner, "repo": name, "pull_number": pr_number},
                )
                if isinstance(result, str):
                    return result
            except Exception as exc:
                logger.warning("MCP get_pr_diff failed, falling back to PyGithub/REST: %s", exc)

        headers = {"Accept": "application/vnd.github.v3.diff"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        url = f"https://api.github.com/repos/{owner}/{name}/pulls/{pr_number}"
        response = httpx.get(url, headers=headers, timeout=30.0, follow_redirects=True)
        response.raise_for_status()
        return response.text

    def get_pr_files(self, repo: str, pr_number: int) -> list[dict[str, Any]]:
        """Return changed files and patches for a Pull Request."""
        owner, name = self._split_repo(repo)
        if self.use_mcp:
            try:
                result = self._call_mcp(
                    "get_pull_request_files",
                    {"owner": owner, "repo": name, "pull_number": pr_number},
                )
                if isinstance(result, list):
                    return [
                        {
                            "filename": item.get("filename", ""),
                            "status": item.get("status", "modified"),
                            "additions": item.get("additions", 0),
                            "deletions": item.get("deletions", 0),
                            "patch": item.get("patch", ""),
                        }
                        for item in result
                    ]
            except Exception as exc:
                logger.warning("MCP get_pr_files failed, falling back to PyGithub: %s", exc)

        gh = self._get_pygithub()
        pr = gh.get_repo(f"{owner}/{name}").get_pull(pr_number)
        return [
            {
                "filename": f.filename,
                "status": f.status,
                "additions": f.additions,
                "deletions": f.deletions,
                "patch": f.patch or "",
            }
            for f in pr.get_files()
        ]

    def get_issue(self, repo: str, issue_number: int) -> dict[str, Any]:
        """Fetch details of a GitHub Issue, including available repo labels."""
        owner, name = self._split_repo(repo)
        if self.use_mcp:
            try:
                result = self._call_mcp(
                    "get_issue",
                    {"owner": owner, "repo": name, "issue_number": issue_number},
                )
                if isinstance(result, dict):
                    return {
                        "number": result.get("number", issue_number),
                        "title": result.get("title", ""),
                        "body": result.get("body") or "",
                        "state": result.get("state", "open"),
                        "labels": [
                            lbl["name"] if isinstance(lbl, dict) else str(lbl)
                            for lbl in result.get("labels", [])
                        ],
                    }
            except Exception as exc:
                logger.warning("MCP get_issue failed, falling back to PyGithub: %s", exc)

        gh = self._get_pygithub()
        gh_repo = gh.get_repo(f"{owner}/{name}")
        issue = gh_repo.get_issue(issue_number)
        return {
            "number": issue.number,
            "title": issue.title,
            "body": issue.body or "",
            "state": issue.state,
            "labels": [lbl.name for lbl in issue.labels],
        }

    def list_open_issues(self, repo: str, limit: int = 30) -> list[dict[str, Any]]:
        """List open issues in a repository (excluding pull requests)."""
        owner, name = self._split_repo(repo)
        if self.use_mcp:
            try:
                result = self._call_mcp(
                    "list_issues",
                    {"owner": owner, "repo": name, "state": "open", "per_page": limit},
                )
                if isinstance(result, list):
                    return [
                        {
                            "number": item.get("number"),
                            "title": item.get("title", ""),
                            "labels": [
                                lbl["name"] if isinstance(lbl, dict) else str(lbl)
                                for lbl in item.get("labels", [])
                            ],
                        }
                        for item in result
                        if "pull_request" not in item
                    ][:limit]
            except Exception as exc:
                logger.warning("MCP list_open_issues failed, falling back to PyGithub: %s", exc)

        gh = self._get_pygithub()
        gh_repo = gh.get_repo(f"{owner}/{name}")
        issues = []
        for issue in gh_repo.get_issues(state="open"):
            if issue.pull_request is not None:
                continue
            issues.append(
                {
                    "number": issue.number,
                    "title": issue.title,
                    "labels": [lbl.name for lbl in issue.labels],
                }
            )
            if len(issues) >= limit:
                break
        return issues

    def list_repo_labels(self, repo: str) -> list[str]:
        """List existing label names in a repository (PyGithub helper)."""
        owner, name = self._split_repo(repo)
        gh = self._get_pygithub()
        gh_repo = gh.get_repo(f"{owner}/{name}")
        return [label.name for label in gh_repo.get_labels()]

    def get_file_content(self, repo: str, path: str) -> str | None:
        """Fetch a repository text file (e.g. CONTRIBUTING.md) if it exists."""
        owner, name = self._split_repo(repo)
        try:
            gh = self._get_pygithub()
            content = gh.get_repo(f"{owner}/{name}").get_contents(path)
            if isinstance(content, list):
                return None
            return content.decoded_content.decode("utf-8", errors="replace")
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Write tools (ONLY callable from the human approval flow)
    # ------------------------------------------------------------------

    def post_pr_comment(self, repo: str, pr_number: int, body: str) -> dict[str, Any]:
        """Post a comment on a Pull Request (or Issue). Requires allow_writes=True."""
        validate_github_action("comment")
        self._require_write_access("post_pr_comment")
        owner, name = self._split_repo(repo)

        if self.use_mcp:
            try:
                result = self._call_mcp(
                    "add_issue_comment",
                    {"owner": owner, "repo": name, "issue_number": pr_number, "body": body},
                )
                if isinstance(result, dict):
                    return {
                        "id": result.get("id"),
                        "url": result.get("html_url", ""),
                        "body": body,
                    }
            except Exception as exc:
                logger.warning("MCP post_pr_comment failed, falling back to PyGithub: %s", exc)

        gh = self._get_pygithub()
        issue = gh.get_repo(f"{owner}/{name}").get_issue(pr_number)
        comment = issue.create_comment(body)
        return {"id": comment.id, "url": comment.html_url, "body": comment.body}

    def add_labels(self, repo: str, issue_number: int, labels: list[str]) -> list[str]:
        """Add labels to a GitHub Issue or Pull Request. Requires allow_writes=True."""
        validate_github_action("label")
        self._require_write_access("add_labels")
        owner, name = self._split_repo(repo)

        if self.use_mcp:
            try:
                self._call_mcp(
                    "update_issue",
                    {"owner": owner, "repo": name, "issue_number": issue_number, "labels": labels},
                )
                return labels
            except Exception as exc:
                logger.warning("MCP add_labels failed, falling back to PyGithub: %s", exc)

        gh = self._get_pygithub()
        issue = gh.get_repo(f"{owner}/{name}").get_issue(issue_number)
        issue.add_to_labels(*labels)
        return [lbl.name for lbl in issue.labels]
