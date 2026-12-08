"""PII detection and redaction utilities.

Masks Indian PAN numbers ([REDACTED_PAN]) and 12-digit Aadhaar numbers
([REDACTED_AADHAAR]) while strictly preserving valid 15-character GSTINs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Valid 15-character Indian GSTIN:
# 2-digit state code + 10-char PAN + entity number + 'Z' + checksum
GSTIN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])\d{2}[A-Za-z]{5}\d{4}[A-Za-z][1-9A-Za-z][Zz][0-9A-Za-z](?![A-Za-z0-9])"
)

# Standalone 10-character Indian PAN: 5 letters + 4 digits + 1 letter
PAN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]{5}\d{4}[A-Za-z](?![A-Za-z0-9])"
)

# 12-digit Indian Aadhaar: grouped 4-4-4 (space or hyphen) or continuous 12 digits
AADHAAR_PATTERN = re.compile(
    r"(?<![\dA-Za-z₹$€£])(?:\d{4}[\s-]\d{4}[\s-]\d{4}|\d{12})(?![\dA-Za-z])"
)

# Single-pass combined pattern so GSTIN matches are preserved before PAN/Aadhaar checks
_COMBINED_PII_PATTERN = re.compile(
    rf"(?P<gstin>{GSTIN_PATTERN.pattern})"
    rf"|(?P<pan>{PAN_PATTERN.pattern})"
    rf"|(?P<aadhaar>{AADHAAR_PATTERN.pattern})"
)


@dataclass(frozen=True)
class PIIRedactionResult:
    """Result of applying PII redaction to a text payload."""

    text: str
    pan_count: int = 0
    aadhaar_count: int = 0
    gstin_preserved_count: int = 0

    @property
    def total_redacted(self) -> int:
        return self.pan_count + self.aadhaar_count


def redact_pii_with_stats(text: str) -> PIIRedactionResult:
    """Redact PAN and Aadhaar numbers from text while preserving valid 15-char GSTINs."""
    if not text:
        return PIIRedactionResult(text=text)

    pan_count = 0
    aadhaar_count = 0
    gstin_count = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal pan_count, aadhaar_count, gstin_count
        if match.group("gstin") is not None:
            gstin_count += 1
            return match.group(0)
        if match.group("pan") is not None:
            pan_count += 1
            return "[REDACTED_PAN]"
        if match.group("aadhaar") is not None:
            aadhaar_count += 1
            return "[REDACTED_AADHAAR]"
        return match.group(0)

    redacted = _COMBINED_PII_PATTERN.sub(_replace, text)
    return PIIRedactionResult(
        text=redacted,
        pan_count=pan_count,
        aadhaar_count=aadhaar_count,
        gstin_preserved_count=gstin_count,
    )


def redact_pii(text: str) -> str:
    """Mask PAN and Aadhaar numbers in text, preserving valid 15-char GSTINs."""
    return redact_pii_with_stats(text).text
