"""Shared test fixtures providing isolated copies of real official statutory PDFs."""

from __future__ import annotations

import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_POLICIES_DIR = REPO_ROOT / "data" / "policies"


def copy_official_policies(dest_dir: Path) -> dict[str, Path]:
    """Copy the real Government of India statutory PDFs into an isolated temp directory."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, Path] = {}
    for pdf_path in sorted(OFFICIAL_POLICIES_DIR.glob("*.pdf")):
        target = dest_dir / pdf_path.name
        shutil.copy2(pdf_path, target)
        copied[pdf_path.name] = target
    assert len(copied) == 7, f"Expected 7 official PDFs in {OFFICIAL_POLICIES_DIR}, found {len(copied)}"
    return copied
