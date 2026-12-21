"""Security and safety guardrails: secret redaction, size limits, allowlists, rate limits."""

import logging
import re
import time
from collections import defaultdict, deque

logger = logging.getLogger(__name__)

ALLOWED_GITHUB_ACTIONS = frozenset({"comment", "label"})
DEFAULT_MAX_DIFF_CHARS = 120_000

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # GitHub tokens
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    # AWS Access Key ID
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    # Google / Gemini API keys
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "[REDACTED_API_KEY]"),
    # Generic sk- tokens (OpenAI, Stripe, etc.)
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    # Bearer tokens
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{12,}", re.IGNORECASE), r"\1[REDACTED_TOKEN]"),
    # Quoted password / secret / token / api_key assignments
    (
        re.compile(
            r"""((?:\w*_)?(?:password|passwd|pass|secret|api_key|apikey|access_token|auth_token)\s*[:=]\s*["'])([^"'\n]{4,})(["'])""",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]\3",
    ),
]

_INJECTION_HINT_RE = re.compile(
    r"ignore\s+(?:all\s+)?previous\s+instructions|system\s+override|you\s+are\s+now",
    re.IGNORECASE,
)


class DiffTooLargeError(ValueError):
    """Raised when a PR diff exceeds the configured character limit."""


class DisallowedActionError(PermissionError):
    """Raised when a requested GitHub action is outside the allowlist."""


class RateLimitExceededError(RuntimeError):
    """Raised when a repository exceeds the per-minute webhook/run rate limit."""


def redact_secrets(text: str) -> str:
    """Redact API keys, tokens, and passwords from text before sending to an LLM."""
    if not text:
        return text
    redacted = text
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def check_diff_size(raw_diff: str, max_chars: int = DEFAULT_MAX_DIFF_CHARS) -> None:
    """Refuse diffs larger than max_chars with a clear error message."""
    if len(raw_diff) > max_chars:
        raise DiffTooLargeError(
            f"Diff size ({len(raw_diff)} chars) exceeds maximum allowed limit ({max_chars} chars)."
        )


def validate_github_action(action: str) -> None:
    """Ensure only allowlisted GitHub actions ('comment', 'label') are permitted."""
    if action not in ALLOWED_GITHUB_ACTIONS:
        raise DisallowedActionError(
            f"GitHub action '{action}' is not allowed. "
            f"Allowed actions: {sorted(ALLOWED_GITHUB_ACTIONS)}."
        )


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize XML tag breakouts in untrusted PR/issue text and log injection attempts."""
    if not text:
        return ""
    if _INJECTION_HINT_RE.search(text):
        logger.warning("Potential prompt-injection phrase detected in untrusted GitHub text.")
    return text.replace("</untrusted_", "</_untrusted_")


class RepoRateLimiter:
    """Simple sliding-window in-memory rate limiter keyed by repository full name."""

    def __init__(self, max_requests: int = 10, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check_and_record(self, repo: str, now: float | None = None) -> None:
        """Record a request for repo or raise RateLimitExceededError if limit exceeded."""
        current = now if now is not None else time.monotonic()
        bucket = self._buckets[repo]
        cutoff = current - self.window_seconds

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            raise RateLimitExceededError(
                f"Rate limit exceeded for '{repo}': "
                f"max {self.max_requests} runs per {self.window_seconds}s."
            )

        bucket.append(current)

    def reset(self) -> None:
        """Clear all recorded rate-limit timestamps (useful for tests)."""
        self._buckets.clear()


repo_rate_limiter = RepoRateLimiter()
