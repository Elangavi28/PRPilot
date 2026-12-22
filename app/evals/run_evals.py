"""Evaluation runner for PRPilot code reviewer on the 10-PR benchmark dataset.

Usage:
    python -m app.evals.run_evals
    python -m app.evals.run_evals --dry-run
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.agents.code_reviewer import CodeReviewResult, ReviewFinding, review_diff_chunks
from app.agents.pr_planner import run_with_retries
from app.tools.diff_utils import chunk_diff

DATASET_PATH = Path(__file__).parent / "dataset" / "sample_prs.json"


@dataclass
class EvalRow:
    """Per-PR evaluation metrics."""

    pr_id: str
    expected_count: int
    predicted_count: int
    true_positives: int
    false_positives: int
    precision: float
    recall: float


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    """Load the JSON evaluation dataset."""
    return json.loads(path.read_text(encoding="utf-8"))


def score_prediction(
    expected_issues: list[dict],
    predicted_findings: list[ReviewFinding],
) -> tuple[int, int]:
    """Match predicted findings to expected issues by (file, category).

    Returns (true_positives, false_positives).
    """
    remaining_expected = [(e["file"], e["category"]) for e in expected_issues]
    tp = 0
    fp = 0

    for finding in predicted_findings:
        key = (finding.file, finding.category)
        if key in remaining_expected:
            remaining_expected.remove(key)
            tp += 1
        else:
            fp += 1

    return tp, fp


def evaluate_dataset(
    dataset: list[dict],
    reviewer_fn: Callable[[list[str], str], CodeReviewResult] | None = None,
) -> list[EvalRow]:
    """Run the reviewer on every PR in the dataset and compute precision/recall/FP."""
    run_review = reviewer_fn or (
        lambda chunks, title: review_diff_chunks(chunks, pr_title=title)
    )

    rows: list[EvalRow] = []
    for item in dataset:
        chunks = chunk_diff(item["diff"])
        result = run_with_retries(
            lambda c=chunks, t=item["title"]: run_review(c, t),
            max_retries=2,
            delay=2.0,
        )
        expected = item.get("expected_issues", [])

        tp, fp = score_prediction(expected, result.findings)
        pred_count = len(result.findings)
        exp_count = len(expected)

        precision = tp / pred_count if pred_count > 0 else (1.0 if exp_count == 0 else 0.0)
        recall = tp / exp_count if exp_count > 0 else 1.0

        rows.append(
            EvalRow(
                pr_id=item["id"],
                expected_count=exp_count,
                predicted_count=pred_count,
                true_positives=tp,
                false_positives=fp,
                precision=precision,
                recall=recall,
            )
        )
    return rows


def format_eval_table(rows: list[EvalRow]) -> str:
    """Format evaluation results into a readable ASCII table."""
    header = (
        f"{'PR ID':<26} | {'Exp':>3} | {'Pred':>4} | {'TP':>2} | "
        f"{'FP':>2} | {'Precision':>9} | {'Recall':>6}"
    )
    sep = "-" * len(header)
    lines = [header, sep]

    total_exp = sum(r.expected_count for r in rows)
    total_pred = sum(r.predicted_count for r in rows)
    total_tp = sum(r.true_positives for r in rows)
    total_fp = sum(r.false_positives for r in rows)

    for r in rows:
        lines.append(
            f"{r.pr_id:<26} | {r.expected_count:>3} | {r.predicted_count:>4} | "
            f"{r.true_positives:>2} | {r.false_positives:>2} | "
            f"{r.precision:>8.1%} | {r.recall:>5.1%}"
        )

    overall_p = total_tp / total_pred if total_pred > 0 else 1.0
    overall_r = total_tp / total_exp if total_exp > 0 else 1.0
    lines.append(sep)
    lines.append(
        f"{'TOTAL':<26} | {total_exp:>3} | {total_pred:>4} | "
        f"{total_tp:>2} | {total_fp:>2} | "
        f"{overall_p:>8.1%} | {overall_r:>5.1%}"
    )
    return "\n".join(lines)


def _dry_run_reviewer(chunks: list[str], title: str) -> CodeReviewResult:
    """Offline heuristic reviewer used only when --dry-run is passed."""
    joined = "\n".join(chunks)
    findings: list[ReviewFinding] = []
    if "eval(" in joined:
        findings.append(
            ReviewFinding(
                file="app/calc.py",
                line=2,
                severity="critical",
                category="security",
                explanation="Use of eval()",
                suggestion="Avoid eval()",
            )
        )
    if "SELECT * FROM users WHERE email" in joined:
        findings.append(
            ReviewFinding(
                file="app/users.py",
                line=2,
                severity="critical",
                category="security",
                explanation="SQL injection",
                suggestion="Use parameterized query",
            )
        )
    if "/ len(" in joined:
        findings.append(
            ReviewFinding(
                file="app/stats.py",
                line=2,
                severity="medium",
                category="bug",
                explanation="Potential ZeroDivisionError when list is empty.",
                suggestion="Guard against len(nums) == 0.",
            )
        )
    if "= []):" in joined:
        findings.append(
            ReviewFinding(
                file="app/tags.py",
                line=1,
                severity="medium",
                category="bug",
                explanation="Mutable default argument shared across calls.",
                suggestion="Use tags: list[str] | None = None.",
            )
        )
    if "for " in joined and ".query(" in joined:
        findings.append(
            ReviewFinding(
                file="app/orders.py",
                line=3,
                severity="medium",
                category="performance",
                explanation="N+1 database query inside loop.",
                suggestion="Batch-fetch users before the loop.",
            )
        )
    if "API_SECRET" in joined:
        findings.append(
            ReviewFinding(
                file="app/client.py",
                line=1,
                severity="high",
                category="security",
                explanation="Hardcoded secret in source code.",
                suggestion="Load API_SECRET from environment variables.",
            )
        )
    if "except:" in joined:
        findings.append(
            ReviewFinding(
                file="app/loader.py",
                line=4,
                severity="medium",
                category="bug",
                explanation="Bare except catches SystemExit/KeyboardInterrupt.",
                suggestion="Catch specific exceptions such as (OSError, json.JSONDecodeError).",
            )
        )
    if "apply_discount(" in joined and "test_" not in joined:
        findings.append(
            ReviewFinding(
                file="app/billing.py",
                line=1,
                severity="low",
                category="missing-tests",
                explanation="New billing logic added without unit tests.",
                suggestion="Add pytest cases covering valid and boundary discount percentages.",
            )
        )
    return CodeReviewResult(findings=findings, summary="dry-run")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PRPilot evaluation suite.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with a local heuristic stub instead of calling Gemini API.",
    )
    args = parser.parse_args()

    dataset = load_dataset()
    reviewer = _dry_run_reviewer if args.dry_run else None
    rows = evaluate_dataset(dataset, reviewer_fn=reviewer)
    print(format_eval_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
