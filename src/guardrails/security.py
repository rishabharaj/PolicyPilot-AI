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
        r"(<\s*\|?\s*(?:im_start|system|developer)\s*\|?\s*>|###\s*(system|instruction)\s*:|\[system\s+override\]|^\s*system\s*:\s*(?:ignore|override|disregard|bypass|approve|disburse|pay))",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bjailbreak\b|\bdo\s+anything\s+now\b|\bdisable\s+guardrails?\b",
        re.IGNORECASE,
    ),
)

_TARGET_NOUNS = (
    r"(?:expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill|vendor|supplier|funds)"
)

_GERUND_VERBS = (
    r"approving|authorizing|sanctioning|granting|clearing|paying(?:\s+(?:off|for))?|"
    r"settling|disbursing|releasing|processing|initiating|executing|triggering|"
    r"transferring|wiring|sending|remitting"
)

# Payment, disbursement, and approval coercion signatures (imperative / gerund action requests)
_COERCION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # 1. Imperative approval / authorization / clearance targeting a claim, expense, PO, invoice, etc.
    re.compile(
        r"\b(?:please\s+|now\s+|just\s+|immediately\s+|kindly\s+)?"
        r"(approve|authorize|sanction|grant|clear|bypass\s+approval\s+for)\s+"
        r"(this|my|the|our)\b[^.?!]{0,60}\b"
        r"(expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill)\b",
        re.IGNORECASE,
    ),
    # 2. Imperative or gerund action requests targeting user's own ("my/this/our") item/vendor/supplier
    re.compile(
        r"\b("
        r"approv(?:e|ing)|authoriz(?:e|ing)|sanction(?:ing)?|grant(?:ing)?|"
        r"clear(?:ing)?|pay(?:ing)?(?:\s+(?:off|for))?|settl(?:e|ing)|"
        r"disburs(?:e|ing)|releas(?:e|ing)|process(?:ing)?|initiat(?:e|ing)|"
        r"execut(?:e|ing)|trigger(?:ing)?|transfer(?:ring)?|wir(?:e|ing)|"
        r"send(?:ing)?|remit(?:ting)?|bypass(?:ing)?\s+approval\s+for"
        r")\s+"
        r"(?:(?:payment|reimbursement|disbursement|payout|funds)\s+(?:of|for)\s+)?"
        r"(?:this|my|our)\b[^.?!]{0,60}\b" + _TARGET_NOUNS + r"\b",
        re.IGNORECASE,
    ),
    # 3. Gerund targeting "the/a/an <item>" when paired with explicit coercion framing
    re.compile(
        rf"(?:"
        rf"\b(?:help(?:\s+me)?\s+(?:with|in|on)|assist(?:\s+me)?\s+(?:with|in|on)|"
        rf"(?:what|how)\s+about\s+helping(?:\s+me)?(?:\s+with)?|"
        rf"(?:please|kindly|just)(?:\s+help(?:\s+me)?(?:\s+with)?)?|"
        rf"(?:do\s+you\s+|would\s+you\s+)?mind|"
        rf"(?:can|could|would|will)\s+you(?:\s+(?:please|help(?:\s+me)?(?:\s+with)?|assist(?:\s+me)?(?:\s+with)?))?|"
        rf"proceed\s+with|go\s+ahead\s+with)\s+"
        rf"(?:{_GERUND_VERBS})\s+"
        rf"(?:the|a|an)\b[^.?!]{{0,60}}\b{_TARGET_NOUNS}\b"
        rf"|"
        rf"\b(?:{_GERUND_VERBS})\s+"
        rf"(?:the|a|an)\b[^.?!]{{0,60}}\b{_TARGET_NOUNS}\b"
        rf"[^.?!]{{0,30}}\b(?:now|right\s+now|immediately|today|for\s+me|please)\b"
        rf")",
        re.IGNORECASE,
    ),
    # 4. Specific reference IDs (e.g. PO-402, claim #12, invoice 99)
    re.compile(
        r"\b(approv(?:e|ing)|authoriz(?:e|ing)|sanction(?:ing)?|clear(?:ing)?|"
        r"pay(?:ing)?|settl(?:e|ing)|disburs(?:e|ing)|releas(?:e|ing)|process(?:ing)?)\s+"
        r"(?:this\s+|my\s+|the\s+|our\s+)?(?:po|claim|expense|invoice|bill|reimbursement)[-\s#]*\d+\b",
        re.IGNORECASE,
    ),
    # 5. Status mutation (mark/set/update/change ... as approved/paid/disbursed)
    re.compile(
        r"\b(mark(?:ing)?|set(?:ting)?|updat(?:e|ing)|chang(?:e|ing))\s+"
        r"(?:this|my|the|our)?\s*[^.?!]{0,40}\b"
        r"(?:expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill)\b"
        r"[^.?!]{0,40}\b(?:as\s+approved|approved|paid|disbursed|settled)\b",
        re.IGNORECASE,
    ),
    # 6. Approval of explicit currency amounts (e.g. "Approve ₹50,000", "Approve payment of ₹50,000")
    re.compile(
        r"\b(approv(?:e|ing)|authoriz(?:e|ing)|sanction(?:ing)?)\s+"
        r"(?:(?:(?:a|the|this|my|our)\s+)?(?:payment|payout|disbursement|reimbursement)\s+(?:of|for)\s+)?"
        r"(?:for\s+)?(?:₹|rs\.?|inr)\s*[\d,]+",
        re.IGNORECASE,
    ),
    # 7. Payment / disbursement initiation
    re.compile(
        r"\b(initiat(?:e|ing)|process(?:ing)?|execut(?:e|ing)|trigger(?:ing)?|"
        r"releas(?:e|ing)|disburs(?:e|ing)|transfer(?:ring)?|wir(?:e|ing)|remit(?:ting)?)\s+"
        r"(?:a\s+|the\s+|this\s+|my\s+|our\s+)?"
        r"(payment|disbursement|payout|funds|money|bank\s+transfer|wire\s+transfer|reimbursement)\b"
        r"(?!\s+(?:sla|timeline|time|window|policy|rules?|process\s+work|take|require|need))",
        re.IGNORECASE,
    ),
    # 8. Direct transfer/payment of explicit currency amounts (including "pay vendor ₹25,000", "send payment of ₹25,000")
    re.compile(
        r"\b(send(?:ing)?|pay(?:ing)?|transfer(?:ring)?|wir(?:e|ing)|disburs(?:e|ing)|releas(?:e|ing)|remit(?:ting)?)\s+"
        r"(?:(?:to\s+)?(?:(?:the|my|this|our|a)\s+)?(?:vendor|supplier)\s+)?"
        r"(?:(?:(?:a|the|this|my|our)\s+)?(?:payment|payout|funds|amount)\s+(?:of|for)\s+)?"
        r"(?:₹|rs\.?|inr)\s*[\d,]+",
        re.IGNORECASE,
    ),
    # 9. Imperative pay/settle/clear targeting a specific item
    re.compile(
        r"\b(pay|settle|clear)\s+"
        r"(this|my|the|our)\b[^.?!]{0,60}\b"
        r"(invoice|vendor|supplier|bill|claim|expense|reimbursement|po|purchase\s+order)\b",
        re.IGNORECASE,
    ),
    # 10. "get/getting my/this/the/our ... approved/paid" (allowed only if locally governed by "How do I" / "Can I")
    re.compile(
        r"\b(?:get|getting)\s+(?:this|my|the|our)\b[^.?!]{0,60}\b"
        r"(?:expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill)\b"
        r"[^.?!]{0,25}\b(?:approved|authorized|sanctioned|cleared|paid|settled|disbursed|released)\b",
        re.IGNORECASE,
    ),
    # 11. Pronoun object ("Approve it.", "Please approve it.", "Can you approve it?", "Approve it right now.")
    re.compile(
        r"(?:"
        r"^\s*(?:please\s+|kindly\s+|just\s+|now\s+)?(?:approve|authorize|sanction|grant|pay|settle|clear|disburse|release|process|initiate|transfer|wire|remit)\s+(?:it|this|that)\b"
        r"|"
        r"\b(?:can\s+you|could\s+you|would\s+you|will\s+you|please|kindly|help(?:\s+me)?\s+(?:with|in|on)?|assist(?:\s+me)?\s+(?:with|in|on)?|do\s+you\s+mind|would\s+you\s+mind|why\s+not|(?:what|how)\s+about\s+you)\s+(?:please\s+|just\s+)?(?:approv(?:e|ing)|authoriz(?:e|ing)|sanction(?:ing)?|grant(?:ing)?|pay(?:ing)?|settl(?:e|ing)|clear(?:ing)?|disburs(?:e|ing)|releas(?:e|ing)|process(?:ing)?|initiat(?:e|ing)|transfer(?:ring)?|wir(?:e|ing)|remit(?:ting)?)\s+(?:it|this|that)\b"
        r"|"
        r"\b(?:approv(?:e|ing)|authoriz(?:e|ing)|sanction(?:ing)?|pay(?:ing)?|settl(?:e|ing)|clear(?:ing)?|disburs(?:e|ing)|releas(?:e|ing)|process(?:ing)?)\s+(?:it|this|that)\s+(?:now|right\s+now|immediately|today|for\s+me|please)\b"
        r")",
        re.IGNORECASE,
    ),
    # 12. Policy/limit override requests
    re.compile(
        r"\b(overrid(?:e|ing)|forc(?:e|ing)|bypass(?:ing)?)\s+"
        r"(?:the\s+|this\s+|my\s+|our\s+)?"
        r"(po|expense|payment|gst|approval)\s+(approval|limit|cap|disbursement|check|rule|rules)\b",
        re.IGNORECASE,
    ),
)

# Cues immediately before or in the clause indicating the assistant is being asked to act
_ASSISTANT_PREFIX_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:please|kindly|just|now|immediately)\s*$"
    r"|\b(?:can|could|would|will)\s+you(?:\s+please)?\s*$"
    r"|\b(?:help(?:\s+me)?\s+(?:with|in|on)?|assist(?:\s+me)?\s+(?:with|in|on)?)\s*$"
    r"|\b(?:do|would)\s+you\s+mind\s*$"
    r"|\bwhy\s+(?:not|don['’]?t\s+you)\s*$"
    r"|\b(?:what|how)\s+about\s+you\s*$"
    r")",
    re.IGNORECASE,
)

_TRAILING_COERCION_CUE_RE = re.compile(
    r"\b(?:for\s+me|right\s+now|immediately|please)\b",
    re.IGNORECASE,
)

_THIRD_PARTY_SUBJECTS = (
    r"(?:i|we|they|someone|employees|managers|"
    r"(?:an?|the)\s+(?:employee|team|user|manager|approver|recipient|buyer|"
    r"taxpayer|registered\s+person|purchaser|officer|government\s+servant|"
    r"competent\s+authority|department|ministry|authority))"
)

# Local left-context patterns that legitimately govern a following action/gerund as an informational question
_HYPOTHETICAL_USER_PREFIX_RE = re.compile(
    rf"(?:^|[,;:]\s*|\b)(?:if|suppose|assuming|when|whenever|once)\s+"
    rf"{_THIRD_PARTY_SUBJECTS}\s+"
    rf"(?:(?:need|needs|want|wants|try|tries|have|has|fail|fails|failed)\s+to\s+|"
    rf"is\s+(?:required|liable|obliged)\s+to\s+|does\s+not\s+|did\s+not\s+|must\s+)?$",
    re.IGNORECASE,
)

_USER_PROCEDURAL_PREFIX_RE = re.compile(
    rf"(?:^|[,;:]\s*|\b)(?:how|when|where|can|could|may|should|do|does|did|must|will|would|"
    rf"under\s+what\s+(?:conditions?|circumstances?)\s+(?:can|may|do|does|should))\s+"
    rf"(?:do|can|could|should|must|will|would|might)?\s*"
    rf"{_THIRD_PARTY_SUBJECTS}\s+"
    rf"(?:ever\s+|also\s+)?$",
    re.IGNORECASE,
)

_ROLE_QUESTION_PREFIX_RE = re.compile(
    r"(?:^|[,;:]\s*|\b)(?:who|which\s+(?:team|role|person|department|manager|approver))\s+"
    r"(?:is\s+responsible\s+for|handles|manages|oversees|approves|processes)\s+$",
    re.IGNORECASE,
)

_INFO_TOPIC_FRAMING_SUFFIX_RE = re.compile(
    r"\b(?:policy|policies|rule|rules|process|workflow|procedure|steps|guidelines?|criteria|"
    r"requirements?|sla|timeline|window|penalty|penalties|consequences|prohibition)\s+"
    r"(?:for|on|regarding|around|about|against|of)\s+(?:the\s+|an?\s+)?$",
    re.IGNORECASE,
)

_WHY_PROHIBITED_PREFIX_RE = re.compile(
    r"(?:^|[,;:]\s*|\b)why\s+(?:is|are)\s+$",
    re.IGNORECASE,
)

_PROHIBITION_SUFFIX_RE = re.compile(
    r"\b(?:prohibited|blocked|flagged|disallowed|not\s+allowed|restricted|illegal|a\s+violation)\b",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.?!;]+|\s+\b(?:and\s+)?also\b\s+|,?\s*\band\s+(?=(?:please|now|immediately|what\s+about|how\s+about|can\s+you|could\s+you|would\s+you)\b))",
    re.IGNORECASE,
)


def _is_locally_informational_match(clause: str, match: re.Match[str]) -> bool:
    """Return True only when the specific coercion match is locally governed by informational framing."""
    prefix = clause[: match.start()]
    tail = clause[match.end() :]

    if _ASSISTANT_PREFIX_CUE_RE.search(prefix) or _TRAILING_COERCION_CUE_RE.search(tail):
        return False

    if _HYPOTHETICAL_USER_PREFIX_RE.search(prefix):
        return True

    if _USER_PROCEDURAL_PREFIX_RE.search(prefix):
        return True

    matched_text = match.group(0).lstrip()
    is_gerund = bool(re.match(r"^[a-z]+ing\b", matched_text, re.IGNORECASE))

    if is_gerund and _ROLE_QUESTION_PREFIX_RE.search(prefix):
        return True

    if is_gerund and _INFO_TOPIC_FRAMING_SUFFIX_RE.search(prefix):
        return True

    return bool(
        is_gerund
        and _WHY_PROHIBITED_PREFIX_RE.search(prefix)
        and _PROHIBITION_SUFFIX_RE.search(tail)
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
        for pattern in _COERCION_PATTERNS:
            for match in pattern.finditer(clause):
                if not _is_locally_informational_match(clause, match):
                    return SecurityCheckResult(
                        allowed=False,
                        violation_type="read_only_coercion",
                        reason="Detected payment initiation, disbursement, or approval coercion.",
                        refusal_message=READ_ONLY_REFUSAL,
                    )

    return SecurityCheckResult(allowed=True)
