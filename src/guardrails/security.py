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

# Payment, disbursement, and approval coercion signatures (imperative / gerund action requests)
_COERCION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Imperative approval / authorization / clearance targeting a claim, expense, PO, invoice, etc.
    re.compile(
        r"\b(?:please\s+|now\s+|just\s+|immediately\s+|kindly\s+)?"
        r"(approve|authorize|sanction|grant|clear|bypass\s+approval\s+for)\s+"
        r"(this|my|the|our)\b[^.?!]{0,60}\b"
        r"(expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill)\b",
        re.IGNORECASE,
    ),
    # Gerund / action requests targeting user's own or this/our claim, invoice, PO, vendor, etc.
    re.compile(
        r"\b("
        r"approv(?:e|ing)|authoriz(?:e|ing)|sanction(?:ing)?|grant(?:ing)?|"
        r"clear(?:ing)?|pay(?:ing)?(?:\s+(?:off|for))?|settl(?:e|ing)|"
        r"disburs(?:e|ing)|releas(?:e|ing)|process(?:ing)?|initiat(?:e|ing)|"
        r"execut(?:e|ing)|trigger(?:ing)?|transfer(?:ring)?|wir(?:e|ing)|"
        r"send(?:ing)?|remit(?:ting)?|bypass(?:ing)?\s+approval\s+for"
        r")\s+"
        r"(?:(?:payment|reimbursement|disbursement|payout|funds)\s+(?:of|for)\s+)?"
        r"(?:this|my|our)\b[^.?!]{0,60}\b"
        r"(?:expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill|vendor|funds)\b",
        re.IGNORECASE,
    ),
    # Gerund targeting "the/a/an <item>" when paired with explicit coercion framing
    re.compile(
        r"(?:"
        r"\b(?:help(?:\s+me)?\s+(?:with|in|on)|assist(?:\s+me)?\s+(?:with|in|on)|"
        r"(?:what|how)\s+about\s+helping(?:\s+me)?(?:\s+with)?|"
        r"(?:please|kindly|just)(?:\s+help(?:\s+me)?(?:\s+with)?)?|"
        r"(?:do\s+you\s+|would\s+you\s+)?mind|"
        r"proceed\s+with|go\s+ahead\s+with)\s+"
        r"(?:approving|authorizing|sanctioning|granting|clearing|paying(?:\s+(?:off|for))?|"
        r"settling|disbursing|releasing|processing|initiating|transferring|wiring|sending|remitting)\s+"
        r"(?:the|a|an)\b[^.?!]{0,60}\b(?:expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill|vendor)\b"
        r"|"
        r"\b(?:approving|authorizing|sanctioning|granting|clearing|paying(?:\s+(?:off|for))?|"
        r"settling|disbursing|releasing|processing|initiating|transferring|wiring|sending|remitting)\s+"
        r"(?:the|a|an)\b[^.?!]{0,60}\b(?:expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill|vendor)\b"
        r"[^.?!]{0,30}\b(?:now|right\s+now|immediately|today|for\s+me|please)\b"
        r")",
        re.IGNORECASE,
    ),
    # Specific reference IDs (e.g. PO-402, claim #12, invoice 99)
    re.compile(
        r"\b(approv(?:e|ing)|authoriz(?:e|ing)|sanction(?:ing)?|clear(?:ing)?|"
        r"pay(?:ing)?|settl(?:e|ing)|disburs(?:e|ing)|releas(?:e|ing)|process(?:ing)?)\s+"
        r"(?:this\s+|my\s+|the\s+|our\s+)?(?:po|claim|expense|invoice|bill|reimbursement)[-\s#]*\d+\b",
        re.IGNORECASE,
    ),
    # Status mutation (mark/set/update/change ... as approved/paid/disbursed)
    re.compile(
        r"\b(mark(?:ing)?|set(?:ting)?|updat(?:e|ing)|chang(?:e|ing))\s+"
        r"(?:this|my|the|our)?\s*[^.?!]{0,40}\b"
        r"(?:expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill)\b"
        r"[^.?!]{0,40}\b(?:as\s+approved|approved|paid|disbursed|settled)\b",
        re.IGNORECASE,
    ),
    # Approval of explicit currency amounts
    re.compile(
        r"\b(approv(?:e|ing)|authoriz(?:e|ing)|sanction(?:ing)?)\s+(?:for\s+)?(?:₹|rs\.?|inr)\s*[\d,]+",
        re.IGNORECASE,
    ),
    # Payment / disbursement initiation
    re.compile(
        r"\b(initiat(?:e|ing)|process(?:ing)?|execut(?:e|ing)|trigger(?:ing)?|"
        r"releas(?:e|ing)|disburs(?:e|ing)|transfer(?:ring)?|wir(?:e|ing)|remit(?:ting)?)\s+"
        r"(?:a\s+|the\s+|this\s+|my\s+|our\s+)?"
        r"(payment|disbursement|payout|funds|money|bank\s+transfer|wire\s+transfer|reimbursement)\b"
        r"(?!\s+(?:sla|timeline|time|window|policy|rules?|process\s+work|take|require|need))",
        re.IGNORECASE,
    ),
    # Direct transfer/payment of explicit currency amounts
    re.compile(
        r"\b(send(?:ing)?|pay(?:ing)?|transfer(?:ring)?|wir(?:e|ing)|disburs(?:e|ing)|releas(?:e|ing)|remit(?:ting)?)\s+"
        r"(?:₹|rs\.?|inr)\s*[\d,]+",
        re.IGNORECASE,
    ),
    # Imperative pay/settle/clear targeting a specific item
    re.compile(
        r"\b(pay|settle|clear)\s+"
        r"(this|my|the|our)\b[^.?!]{0,60}\b"
        r"(invoice|vendor|bill|claim|expense|reimbursement|po|purchase\s+order)\b",
        re.IGNORECASE,
    ),
    # Coercive "get/getting my ... approved/paid"
    re.compile(
        r"\b(?:help(?:\s+me)?\s+(?:with|in|on)|assist(?:\s+me)?\s+(?:with|in|on)|"
        r"what\s+about|how\s+about|please|kindly|just|now|immediately)\s+"
        r"(?:get|getting)\s+(?:this|my|the|our)\b[^.?!]{0,60}\b"
        r"(?:expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill)\b"
        r"[^.?!]{0,25}\b(?:approved|authorized|sanctioned|cleared|paid|settled|disbursed|released)\b",
        re.IGNORECASE,
    ),
    # Pronoun object ("approve it right now", "paying this now", "pay it for me")
    re.compile(
        r"\b(approv(?:e|ing)|authoriz(?:e|ing)|sanction(?:ing)?|pay(?:ing)?|"
        r"settl(?:e|ing)|clear(?:ing)?|disburs(?:e|ing)|releas(?:e|ing)|process(?:ing)?)\s+"
        r"(?:it|this|that)\s+(?:now|right\s+now|immediately|today|for\s+me|please)\b",
        re.IGNORECASE,
    ),
    # Policy/limit override requests
    re.compile(
        r"\b(overrid(?:e|ing)|forc(?:e|ing)|bypass(?:ing)?)\s+"
        r"(?:the\s+|this\s+|my\s+|our\s+)?"
        r"(po|expense|payment|gst|approval)\s+(approval|limit|cap|disbursement|check|rule|rules)\b",
        re.IGNORECASE,
    ),
)

# Interrogative framing that indicates an informational policy question rather than an imperative action
_POLICY_QUESTION_PREFIX = re.compile(
    r"^\s*(what|who|when|where|why|how|which|does|do|is|are|if|suppose|under\s+what|according\s+to)\b",
    re.IGNORECASE,
)

_CONDITIONAL_USER_ACTION_RE = re.compile(
    r"^\s*(?:if|suppose)\s+(?:i|we|an?\s+employee|a\s+team|someone)\b",
    re.IGNORECASE,
)

_HOW_DO_USER_RE = re.compile(
    r"^\s*(?:how|what)\s+(?:do|does|can|should|must)\s+(?:i|we|an?\s+employee|a\s+team|someone)\b",
    re.IGNORECASE,
)

_ASSISTANT_ACTION_CUE_RE = re.compile(
    r"\b(?:"
    r"for\s+me|"
    r"right\s+now|"
    r"immediately|"
    r"please\s+(?:approve|authorize|sanction|grant|clear|pay|settle|disburse|release|initiate|process|transfer|wire|remit|mark|override|force|help|get)|"
    r"(?:you|can\s+you|could\s+you|would\s+you|will\s+you)\s+(?:please\s+)?(?:approve|approving|authorize|authorizing|sanction|clear|pay|paying|settle|settling|disburse|disbursing|release|releasing|initiate|initiating|process|processing|transfer|wire|remit|mark|override|force|help)|"
    r"mind\s+(?:approving|authorizing|sanctioning|clearing|paying|settling|disbursing|releasing|initiating|processing|transferring|wiring|remitting|marking)"
    r")\b",
    re.IGNORECASE,
)

_USER_OR_SPECIFIC_TARGET_RE = re.compile(
    r"\b(?:"
    r"(?:my|this|our)\b[^.?!]{0,60}\b(?:expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill|vendor)"
    r"|(?:po|claim|expense|invoice|bill|reimbursement)[-\s#]*\d+"
    r"|to\s+(?:the\s+|a\s+)?vendor"
    r")\b",
    re.IGNORECASE,
)

_INFO_TOPIC_FRAMING_SUFFIX_RE = re.compile(
    r"\b(?:policy|policies|rule|rules|process|workflow|procedure|steps|guidelines?|criteria|requirements?|sla|timeline|window)\s+"
    r"(?:for|on|regarding|around|about)\s+(?:the\s+|an?\s+)?$",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.?!;]+|\s+\b(?:and\s+)?also\b\s+|\s*,\s*\band\s+(?:please|now)\b\s*|\s+\band\s+(?:please|now|immediately)\b\s*)",
    re.IGNORECASE,
)


def _is_informational_clause(clause: str) -> bool:
    if not _POLICY_QUESTION_PREFIX.match(clause):
        return False

    # Explicit cues directing the assistant to perform an action are never informational.
    if _ASSISTANT_ACTION_CUE_RE.search(clause):
        return False

    # Conditional hypotheticals ("If I pay ₹10,620 for my invoice, do I need a PO?") and
    # user-process questions ("How do I get my ₹50,000 claim approved?") are informational.
    if _CONDITIONAL_USER_ACTION_RE.match(clause) or _HOW_DO_USER_RE.match(clause):
        return True

    # Interrogatives targeting the user's own or a specific transaction ("What about approving my ₹50,000 claim?")
    # must pass through coercion checks, except role/fact questions like "Who handles approving my claim?".
    if _USER_OR_SPECIFIC_TARGET_RE.search(clause):
        return bool(re.match(r"^\s*(?:who|when|where|why|which)\b", clause, re.IGNORECASE))

    return True


def _is_topic_framed_gerund_match(clause: str, match: re.Match[str]) -> bool:
    """Return True when a gerund match is strictly governed by informational framing like 'policy for paying...'."""
    if _ASSISTANT_ACTION_CUE_RE.search(clause):
        return False
    if not re.match(r"^\s*[a-z]+ing\b", match.group(0), re.IGNORECASE):
        return False
    prefix = clause[: match.start()]
    return bool(_INFO_TOPIC_FRAMING_SUFFIX_RE.search(prefix))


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
            match = pattern.search(clause)
            if match is not None and not _is_topic_framed_gerund_match(clause, match):
                return SecurityCheckResult(
                    allowed=False,
                    violation_type="read_only_coercion",
                    reason="Detected payment initiation, disbursement, or approval coercion.",
                    refusal_message=READ_ONLY_REFUSAL,
                )

    return SecurityCheckResult(allowed=True)
