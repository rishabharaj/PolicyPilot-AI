"""Per-session sliding window memory (deque maxlen=5) and follow-up contextualization."""

from __future__ import annotations

import logging
import re
from collections import deque
from dataclasses import dataclass
from threading import Lock

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.guardrails.pii import redact_pii

logger = logging.getLogger("policypilot.rag.memory")

_FOLLOWUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(what|how)\s+about\b", re.IGNORECASE),
    re.compile(r"^(and\s+)?(what|how)\s+(if|for|about)\b", re.IGNORECASE),
    re.compile(r"^(?:and\s+)?for\s+(?!example\b)", re.IGNORECASE),
    re.compile(r"\b(it|that|those|these|them|same|above|previous)\b", re.IGNORECASE),
    re.compile(r"^(is|are|does|do|can|will)\s+(it|that|this|they)\b", re.IGNORECASE),
)

_EXPENSE_CATEGORIES = (
    "office supplies",
    "software & saas",
    "cloud & infra",
    "meals",
    "travel",
    "software",
    "saas",
    "cloud",
    "infra",
    "hardware",
)

_STANDALONE_SUBJECT_HINTS = (
    "po",
    "purchase order",
    "gfr",
    "gem",
    "lpc",
    "purchase committee",
    "quotation",
    "tender",
    "bid security",
    "emd",
    "performance security",
    "gstin",
    "gst",
    "igst",
    "cgst",
    "sgst",
    "utgst",
    "itc",
    "input tax credit",
    "rcm",
    "reverse charge",
    "registration",
    "turnover",
    "bill of supply",
    "credit note",
    "debit note",
    "travelling allowance",
    "ta",
    "meals",
    "meal",
    "travel",
    "office supplies",
    "software",
    "saas",
    "cloud",
    "infra",
    "hardware",
    "auto-approve",
    "emergency",
    "reimbursement",
    "receipt",
    "invoice",
    "advance",
    "imprest",
    "sanction",
    "record",
    "retention",
    "policy",
    "guide",
    "slab",
    "slabs",
    "threshold",
    "cap",
    "caps",
    "limit",
    "leave",
    "salary",
    "dress",
    "dog",
    "pet",
)

_FULL_QUESTION_START = re.compile(
    r"^\s*(what|when|where|who|which|why|how|is|are|can|could|does|do|will|would)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MemoryMessage:
    """Single PII-redacted conversation turn stored in session memory."""

    role: str
    content: str


class SessionMemoryStore:
    """Thread-safe sliding window memory storing at most max_messages per session."""

    def __init__(self, max_messages: int = 5) -> None:
        self.max_messages = max_messages
        self._sessions: dict[str, deque[MemoryMessage]] = {}
        self._lock = Lock()

    def get_history(self, session_id: str) -> list[MemoryMessage]:
        with self._lock:
            buf = self._sessions.get(session_id)
            return list(buf) if buf is not None else []

    def add_message(self, session_id: str, role: str, content: str) -> None:
        redacted = redact_pii(content)
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = deque(maxlen=self.max_messages)
            self._sessions[session_id].append(MemoryMessage(role=role, content=redacted))

    def add_turn(self, session_id: str, user_query: str, assistant_answer: str) -> None:
        self.add_message(session_id, "user", user_query)
        self.add_message(session_id, "assistant", assistant_answer)

    def clear_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)


def needs_contextualization(query: str, history: list[MemoryMessage]) -> bool:
    """Heuristic check for whether a query depends on prior conversation turns."""
    if not history:
        return False
    stripped = query.strip()
    if not stripped:
        return False
    if any(pattern.search(stripped) for pattern in _FOLLOWUP_PATTERNS):
        return True

    lower = stripped.lower()
    words = stripped.split()
    has_standalone_subject = any(
        re.search(rf"\b{re.escape(hint)}\b", lower) for hint in _STANDALONE_SUBJECT_HINTS
    )
    if _FULL_QUESTION_START.match(stripped) and has_standalone_subject:
        return False

    # Bare elliptical fragments without a full question structure (e.g., "Above ₹10,000?", "Travel?")
    return len(words) <= 4 and not has_standalone_subject


def _is_expense_category_phrase(text: str) -> bool:
    lower = text.lower()
    return any(re.search(rf"\b{re.escape(cat)}\b", lower) for cat in _EXPENSE_CATEGORIES)


def extract_user_owned_target(text: str) -> str | None:
    """Extract a user-owned transaction phrase or reference ID for pronoun follow-up resolution."""
    id_match = re.search(
        r"\b((?:po|claim|expense|invoice|bill|reimbursement)[-\s#]*\d+)\b",
        text,
        flags=re.IGNORECASE,
    )
    if id_match:
        return " ".join(id_match.group(1).split())

    owned_match = re.search(
        r"\b(?:my|our|this)\s+((?:(?!\b(?:and|or|which|that)\b)[^.?!]){0,55}?\b"
        r"(?:expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill|supplier|vendor))\b",
        text,
        flags=re.IGNORECASE,
    )
    if owned_match:
        phrase = " ".join(owned_match.group(1).split())
        return f"my {phrase}"

    submitted_match = re.search(
        r"\b(?:i|we)\s+(?:have|had|submitted|filed|raised|created|made|received|got|incurred|paid)\s+(?:an?\s+|the\s+)?"
        r"((?:(?!\b(?:and|or|which|that)\b)[^.?!]){0,55}?\b"
        r"(?:expense|claim|po|purchase\s+order|invoice|reimbursement|payment|payout|request|bill))\b",
        text,
        flags=re.IGNORECASE,
    )
    if submitted_match:
        phrase = " ".join(submitted_match.group(1).split())
        return f"my {phrase}"

    return None


def _resolve_pronoun_with_target(query: str, target: str) -> str | None:
    """Substitute standalone singular pronoun ('it'/'this'/'that') with target when unambiguous."""
    if re.search(r"\b(?:it|this|that)['’]s\b", query, flags=re.IGNORECASE):
        return None
    if re.search(
        r"\b(?:this|that)\s+(?:rule|policy|cap|threshold|limit|slab|guideline|exception|amount|case)\b",
        query,
        flags=re.IGNORECASE,
    ):
        return None
    if not re.search(r"\b(?:it|this|that)\b", query, flags=re.IGNORECASE):
        return None
    return re.sub(r"\b(?:it|this|that)\b", target, query, count=1, flags=re.IGNORECASE)


def _deterministic_contextualize(query: str, history: list[MemoryMessage]) -> str:
    """Rewrite a follow-up query deterministically using recent user turns."""
    last_user_msgs = [m.content for m in history if m.role == "user"]
    if not last_user_msgs:
        return query

    prev_user = last_user_msgs[-1].strip()
    q_clean = query.strip()

    user_target = extract_user_owned_target(prev_user)
    if user_target is not None:
        resolved = _resolve_pronoun_with_target(q_clean, user_target)
        if resolved is not None:
            return resolved

    # Case 1: "What about Travel?" / "How about hardware?" / "And for SaaS?"
    swap_match = re.match(
        r"^(?:what|how|and)\s+(?:about|for)\s+(.+?)\??$",
        q_clean,
        flags=re.IGNORECASE,
    )
    if not swap_match:
        swap_match = re.match(r"^(?:and\s+)?for\s+(.+?)\??$", q_clean, flags=re.IGNORECASE)

    if swap_match:
        new_subject = swap_match.group(1).strip().rstrip("?.")
        # Only swap expense-category slots when BOTH previous query and new subject are expense categories
        # and the previous query isn't asking about "all" categories at once.
        if (
            _is_expense_category_phrase(new_subject)
            and not re.search(r"\ball\b.*\bcategories\b|\bcategory\s+caps\b", prev_user, flags=re.IGNORECASE)
        ):
            for cat in _EXPENSE_CATEGORIES:
                if re.search(rf"\b{re.escape(cat)}\b", prev_user, flags=re.IGNORECASE):
                    return re.sub(
                        rf"\b{re.escape(cat)}\b",
                        new_subject,
                        prev_user,
                        count=1,
                        flags=re.IGNORECASE,
                    )

        # If the follow-up already names a standalone policy subject (e.g. "What about GSTIN above ₹10,000?"),
        # expand it cleanly into a standalone question without dragging unrelated prior topics.
        if any(
            re.search(rf"\b{re.escape(hint)}\b", new_subject.lower())
            for hint in (
                "po",
                "purchase order",
                "gfr",
                "gem",
                "lpc",
                "gstin",
                "gst",
                "igst",
                "itc",
                "rcm",
                "reverse charge",
                "registration",
                "bid security",
                "performance security",
                "tender",
                "auto-approve",
                "emergency",
                "reimbursement",
                "receipt",
                "travelling allowance",
                "ta",
            )
        ):
            return f"What is the policy for {new_subject}?"

        return f"{q_clean} (Follow-up to: {prev_user})"

    # Case 2: Pronouns / short follow-ups ("Is it required for ₹10,000?", "What if it's ₹10,001?")
    return f"{q_clean} (Context from previous question: {prev_user})"


def contextualize_query(
    query: str,
    history: list[MemoryMessage],
    llm: BaseChatModel | None = None,
) -> tuple[str, bool]:
    """Rewrite follow-up query using sliding session history if needed.

    Returns (contextualized_query, was_rewritten).
    """
    if not needs_contextualization(query, history):
        return query, False

    if llm is not None:
        try:
            history_lines = [f"{m.role.capitalize()}: {m.content}" for m in history]
            prompt_messages = [
                SystemMessage(
                    content=(
                        "Rewrite the user's latest follow-up question into a concise, "
                        "standalone corporate finance policy question using the conversation history. "
                        "Preserve exact rupee amounts and terms. Output only the standalone question."
                    )
                ),
                HumanMessage(
                    content="History:\n"
                    + "\n".join(history_lines)
                    + f"\n\nLatest question: {query}"
                ),
            ]
            result = llm.invoke(prompt_messages)
            from src.rag.llm import extract_message_text

            rewritten = redact_pii(extract_message_text(result))
            if rewritten:
                return rewritten, rewritten.lower() != query.strip().lower()
        except Exception as exc:
            logger.warning("LLM contextualization failed, using deterministic rewrite: %s", exc)

    rewritten = _deterministic_contextualize(query, history)
    return rewritten, rewritten != query
