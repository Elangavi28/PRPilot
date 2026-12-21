"""Quick CLI script to fetch and chunk a real PR diff from GitHub.

Usage:
    python -m scripts.fetch_pr owner/repo 1
"""

import argparse
import sys

from app.tools.diff_utils import chunk_diff, estimate_tokens
from app.tools.github_tools import GitHubTools


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and chunk a GitHub PR diff.")
    parser.add_argument("repo", help="Repository in 'owner/repo' format")
    parser.add_argument("pr_number", type=int, help="Pull Request number")
    parser.add_argument("--max-tokens", type=int, default=3000, help="Max tokens per chunk")
    parser.add_argument("--no-mcp", action="store_true", help="Skip MCP and use PyGithub directly")
    args = parser.parse_args()

    tools = GitHubTools(allow_writes=False, use_mcp=not args.no_mcp)
    raw_diff = tools.get_pr_diff(args.repo, args.pr_number)
    chunks = chunk_diff(raw_diff, max_tokens=args.max_tokens)

    print(f"Fetched PR #{args.pr_number} from {args.repo}")
    print(f"Raw diff chars: {len(raw_diff)} | Filtered chunks: {len(chunks)}")
    for idx, chunk in enumerate(chunks, start=1):
        print(f"\n--- Chunk {idx} (~{estimate_tokens(chunk)} tokens) ---")
        print(chunk[:600] + ("..." if len(chunk) > 600 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
