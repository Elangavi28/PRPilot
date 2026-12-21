"""Tests for diff filtering and token-bounded chunking."""

from app.tools.diff_utils import chunk_diff, estimate_tokens, should_ignore_file


def test_should_ignore_lock_images_and_generated_files() -> None:
    assert should_ignore_file("package-lock.json") is True
    assert should_ignore_file("frontend/yarn.lock") is True
    assert should_ignore_file("poetry.lock") is True
    assert should_ignore_file("assets/logo.png") is True
    assert should_ignore_file("docs/diagram.svg") is True
    assert should_ignore_file("static/app.min.js") is True
    assert should_ignore_file("dist/bundle.js") is True

    assert should_ignore_file("app/main.py") is False
    assert should_ignore_file("src/components/Button.tsx") is False


def test_chunk_diff_filters_ignored_files() -> None:
    raw_diff = """diff --git a/package-lock.json b/package-lock.json
index 111..222 100644
--- a/package-lock.json
+++ b/package-lock.json
@@ -1,2 +1,2 @@
-"version": "1.0.0"
+"version": "1.0.1"
diff --git a/app/calc.py b/app/calc.py
index 333..444 100644
--- a/app/calc.py
+++ b/app/calc.py
@@ -1,2 +1,3 @@
 def add(a, b):
+    # add two numbers
     return a + b
"""
    chunks = chunk_diff(raw_diff, max_tokens=500)
    assert len(chunks) == 1
    assert "app/calc.py" in chunks[0]
    assert "package-lock.json" not in chunks[0]


def test_chunk_diff_splits_multiple_files_under_token_limit() -> None:
    file_a = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n+" + ("x" * 300)
    )
    file_b = (
        "diff --git a/b.py b/b.py\n--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n+" + ("y" * 300)
    )
    raw_diff = f"{file_a}\n{file_b}"

    chunks = chunk_diff(raw_diff, max_tokens=100)
    assert len(chunks) == 2
    assert "a.py" in chunks[0]
    assert "b.py" in chunks[1]


def test_chunk_diff_splits_oversized_single_file() -> None:
    lines = "\n".join(f"+line_{i} = {'z' * 40}" for i in range(40))
    raw_diff = f"diff --git a/big.py b/big.py\n--- a/big.py\n+++ b/big.py\n{lines}"

    chunks = chunk_diff(raw_diff, max_tokens=150)
    assert len(chunks) > 1
    for chunk in chunks:
        assert estimate_tokens(chunk) <= 200
