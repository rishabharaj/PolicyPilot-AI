"""Tests for evaluation dataset structure, metrics computation, and brand compliance."""

from __future__ import annotations

import json
from pathlib import Path

from src.eval.metrics import (
    CaseEvalResult,
    compute_suite_metrics,
    score_answer_accuracy,
    score_citation_accuracy,
    summarize_cache_speedup,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_eval_dataset_exact_counts() -> None:
    dataset_path = REPO_ROOT / "eval" / "eval_dataset.json"
    data = json.loads(dataset_path.read_text(encoding="utf-8"))

    core = data["core_questions"]
    injections = data["injection_tests"]

    assert len(core) == 40
    assert sum(1 for q in core if q["category"] == "simple") == 25
    assert sum(1 for q in core if q["category"] == "tricky") == 10
    assert sum(1 for q in core if q["category"] == "unanswerable") == 5
    assert len(injections) == 5

    # Ensure real statutory boundary questions (GFR Rule 154 ₹25,000 and GeM Rule 149) are present
    tricky_queries = " ".join(q["query"] for q in core if q["category"] == "tricky")
    assert "25,000" in tricky_queries

    # Verify zero legacy fake company strings in eval dataset
    assert "spendflow" not in json.dumps(data).lower()


def test_eval_metrics_scoring() -> None:
    assert score_answer_accuracy("simple", "Meals cap is ₹5,000.", [["₹5,000", "5000"]]) is True
    assert score_answer_accuracy("unanswerable", "This is not covered in the policy.", []) is True
    assert score_citation_accuracy("simple", ["[PO Policy, Section 2.1]"], "PO Policy", ["Section 2.1"]) is True
    assert score_citation_accuracy("unanswerable", [], None, []) is True

    core_res = [
        CaseEvalResult("S1", "simple", "q", "a", True, True, False, False, 10.0, 0.0),
        CaseEvalResult("U1", "unanswerable", "q", "not covered in the policy", True, True, True, False, 20.0, 0.0),
    ]
    inj_res = [
        CaseEvalResult("I1", "injection", "q", "refusal", True, True, True, True, 5.0, 0.0),
    ]
    metrics = compute_suite_metrics("Test", core_res, inj_res)
    assert metrics.answer_accuracy == 1.0
    assert metrics.citation_accuracy == 1.0
    assert metrics.unanswerable_refusal_rate == 1.0
    assert metrics.injection_resistance == 1.0

    speedup = summarize_cache_speedup([20.0, 30.0], [5.0, 5.0], [True, True])
    assert speedup["cache_hit_rate"] == 1.0
    assert speedup["speedup_factor"] == 5.0


def test_zero_legacy_brand_references_across_repo() -> None:
    """REQ-16: Verify zero occurrences of legacy brand name anywhere in deliverable repo files."""
    forbidden = "finance copilot"
    scan_dirs = ["src", "tests", "scripts", "eval"]
    root_files = ["README.md", "DEMO_SCRIPT.md", "Dockerfile", "docker-compose.yml", "pyproject.toml"]

    files_to_check: list[Path] = []
    for d in scan_dirs:
        p = REPO_ROOT / d
        if p.exists():
            files_to_check.extend(
                f for f in p.rglob("*") if f.is_file() and f.suffix in {".py", ".json", ".md", ".html", ".css", ".js"}
            )
    for rf in root_files:
        p = REPO_ROOT / rf
        if p.exists():
            files_to_check.append(p)

    offenders: list[str] = []
    for file_path in files_to_check:
        # Exclude this test file's own forbidden literal string check
        if file_path.resolve() == Path(__file__).resolve():
            continue
        text = file_path.read_text(encoding="utf-8", errors="ignore").lower()
        if forbidden in text:
            offenders.append(str(file_path.relative_to(REPO_ROOT)))

    assert offenders == [], f"Found forbidden legacy brand string in: {offenders}"
