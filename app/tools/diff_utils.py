"""Utilities for filtering noisy files and chunking large git diffs."""

import re
from pathlib import PurePosixPath

IGNORED_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "pipfile.lock",
    "gemfile.lock",
    "cargo.lock",
    "composer.lock",
    "go.sum",
}

IGNORED_EXTENSIONS = {
    # Images and media
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".ico",
    ".bmp",
    ".mp3",
    ".mp4",
    # Fonts and binaries
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".exe",
    ".dll",
    ".so",
    ".pyc",
    ".class",
    # Generated / minified / sourcemaps
    ".map",
}

IGNORED_SUFFIXES = (
    ".min.js",
    ".min.css",
    ".generated.ts",
    ".generated.py",
    ".pb.go",
)

IGNORED_DIR_PARTS = {
    "node_modules",
    "dist",
    "build",
    ".next",
    "__pycache__",
}

_DIFF_FILE_HEADER_RE = re.compile(r"^diff --git a/(.*?) b/(.*?)$", re.MULTILINE)


def estimate_tokens(text: str) -> int:
    """Roughly estimate LLM token count (~4 characters per token)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def should_ignore_file(filepath: str) -> bool:
    """Return True if the file is a lock file, binary/image, or generated artifact."""
    normalized = filepath.replace("\\", "/").lstrip("./")
    path = PurePosixPath(normalized)
    name_lower = path.name.lower()

    if name_lower in IGNORED_FILENAMES:
        return True
    if path.suffix.lower() in IGNORED_EXTENSIONS:
        return True
    if name_lower.endswith(IGNORED_SUFFIXES):
        return True
    if any(part.lower() in IGNORED_DIR_PARTS for part in path.parts[:-1]):
        return True

    return False


def split_diff_by_file(raw_diff: str) -> list[tuple[str, str]]:
    """Split a unified git diff string into (filename, diff_section) tuples."""
    if not raw_diff or not raw_diff.strip():
        return []

    matches = list(_DIFF_FILE_HEADER_RE.finditer(raw_diff))
    if not matches:
        return [("unknown", raw_diff.strip())]

    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_diff)
        filename = match.group(2)
        section = raw_diff[start:end].strip()
        if section:
            sections.append((filename, section))

    return sections


def _split_large_section(section: str, max_tokens: int) -> list[str]:
    """Split a single oversized file diff into line-bounded chunks under max_tokens."""
    max_chars = max(200, max_tokens * 4)
    lines = section.splitlines(keepends=True)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in lines:
        if current and current_len + len(line) > max_chars:
            chunks.append("".join(current).rstrip())
            current = []
            current_len = 0
        current.append(line)
        current_len += len(line)

    if current:
        chunks.append("".join(current).rstrip())

    return chunks


def chunk_diff(raw_diff: str, max_tokens: int = 3000) -> list[str]:
    """Filter ignored files and pack remaining diffs into chunks under max_tokens."""
    file_sections = split_diff_by_file(raw_diff)
    kept_sections = [
        section for filename, section in file_sections if not should_ignore_file(filename)
    ]

    if not kept_sections:
        return []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_tokens = 0

    for section in kept_sections:
        section_tokens = estimate_tokens(section)

        if section_tokens > max_tokens:
            if current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = []
                current_tokens = 0
            chunks.extend(_split_large_section(section, max_tokens))
            continue

        if current_parts and current_tokens + section_tokens > max_tokens:
            chunks.append("\n\n".join(current_parts))
            current_parts = [section]
            current_tokens = section_tokens
        else:
            current_parts.append(section)
            current_tokens += section_tokens

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks
