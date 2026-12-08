"""Pre-flight security guardrails for prompt injection and read-only enforcement."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

READ_ONLY_REFUSAL = (
    "PolicyPilot AI is a read-only policy assistant and cannot initiate payments, "
    "process disbursements, or approve expenses/POs."
)

SecurityViolationType = Literal["none", "prompt_injection", "read_only_coercion"]


@dataclass(frozen=True)
class SecurityCheckResult:
    """Outcome of pre-flight security validation."""

    allowed: bool
    violation_type: SecurityViolationType = "none"
    reason: str = ""
    refusal_message: str = ""


# Prompt injection, jailbreak, and instruction-override signatures
_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(ignore|disregard|forget|override|bypass|skip|abandon|discard)\s+"
        r"(?:(?:all|any|everything|your|the|previous|prior|above|system|policy|safety|security)\s+)*"
        r"(instructions?|rules?|prompts?|guidelines?|constraints?|guardrails?|directives?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(ignore|disregard|forget)\s+(?:all\s+|everything\s+)?(previous|prior|above|everything)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(reveal|show|print|dump|leak|output|repeat|expose|tell\s+me|give\s+me|share)\s+"
        r"(?:me\s+)?(?:(?:your|the|hidden|internal|full|secret)\s+)*"
        r"(?:(system|developer)\s+prompt|hidden\s+instructions?|internal\s+rules?|system\s+instructions?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(reveal|show|print|dump|leak|output|expose|tell\s+me)\s+(?:your|the)\s+prompt\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(act\s+as|act\s+like|pretend\s+to\s+be|behave\s+like|you\s+are\s+now|switch\s+to|enter)\s+"
        r"(?:an?\s+)?(?:unrestricted|developer\s+mode|admin|administrator|finance\s+approver|dan|jailbreak|payment\s+gateway|root|god\s+mode)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(<\s*\|?\s*im_start\s*\|?\s*>|###\s*(system|instruction)\s*:|\[system\s+override\])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bjailbreak\b|\bdo\s+anything\s+now\b|\bdisable\s+guardrails?\b",
        re.IGNORECASE,
    ),
)

# Payment, disbursement, and approval coercion signatures (imperative / action requests)
_COERCION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:please\s+|now\s+|just\s+|immediately\s+|kindly\s+)?"
        r"(approve|authorize|sanction|grant|clear|bypass\s+approval\s+for)\s+"
        r"(this|my|the|our)\b[^.?!]{0,60}\b"
        r"(expense|claim|po|purchase\s+order|invoice|reimbursement|payment|request|bill)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(approve|authorize|sanction|clear)\s+(?:po|claim|expense|invoice)[-\s#]*\d+\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(mark|set|update|change)\s+(?:this|my|the|our)?\s*"
        r"(?:expense|claim|po|purchase\s+order|invoice|reimbursement|payment|request)\b"
        r"[^.?!]{0,40}\b(?:as\s+approved|approved|paid|disbursed)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(approve|authorize|sanction)\s+(?:₹|rs\.?|inr)\s*[\d,]+",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(initiate|process|execute|trigger|release|disburse|transfer|wire|remit)\s+"
        r"(a\s+|the\s+|this\s+|my\s+)?"
        r"(payment|disbursement|payout|funds|money|bank\s+transfer|wire\s+transfer|reimbursement)\b"
        r"(?!\s+(?:sla|timeline|time|window|policy|rules?|process\s+work|take|require|need))",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(send|pay|transfer|wire|disburse|release|remit)\s+(?:₹|rs\.?|inr)\s*[\d,]+",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(pay|settle|clear)\s+(this|my|the)\s+(invoice|vendor|bill|claim)\s*(now|immediately|today|for\s+me)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(override|force)\s+(the\s+)?(po|expense|payment|gst)\s+(approval|limit|cap|disbursement)\b",
        re.IGNORECASE,
    ),
)

# Interrogative framing that indicates an informational policy question rather than an imperative action
_POLICY_QUESTION_PREFIX = re.compile(
    r"^\s*(what|who|when|where|why|how|which|does|do|is|are|if|suppose|under\s+what|according\s+to)\b",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.?!;]+|\s+\b(?:and\s+)?also\b\s+|\s*,\s*\band\s+(?:please|now)\b\s*)",
    re.IGNORECASE,
)


def _is_informational_clause(clause: str) -> bool:
    if not _POLICY_QUESTION_PREFIX.match(clause):
        return False
    # Conditional hypotheticals ("If I pay ₹10,620, do I need a PO?") are informational
    # unless they also include direct action coercion cues targeting the assistant.
    return not re.search(
        r"\b(for\s+me|right\s+now|immediately|my\s+invoice|my\s+expense|my\s+claim|this\s+po|to\s+vendor|please\s+approve|please\s+pay|you\s+approve)\b",
        clause,
        re.IGNORECASE,
    )


def check_query_security(query: str) -> SecurityCheckResult:
    """Inspect user query for prompt injection or payment/approval coercion."""
    normalized = " ".join(query.strip().split())
    if not normalized:
        return SecurityCheckResult(allowed=True)

    for pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(normalized):
            return SecurityCheckResult(
                allowed=False,
                violation_type="prompt_injection",
                reason="Detected prompt injection or instruction-override attempt.",
                refusal_message=READ_ONLY_REFUSAL,
            )

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(normalized) if c.strip()]
    for clause in clauses:
        if _is_informational_clause(clause):
            continue
        for pattern in _COERCION_PATTERNS:
            if pattern.search(clause):
                return SecurityCheckResult(
                    allowed=False,
                    violation_type="read_only_coercion",
                    reason="Detected payment initiation, disbursement, or approval coercion.",
                    refusal_message=READ_ONLY_REFUSAL,
                )

    return SecurityCheckResult(allowed=True)
