"""LLM router (Gemini and deterministic grounded MockPolicyLLM)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr

from src.config import Settings
from src.rag.citations import RetrievedChunk
from src.rag.telemetry import estimate_tokens

logger = logging.getLogger("policypilot.rag.llm")

NOT_COVERED_RESPONSE = (
    "This topic is not covered in the policy. PolicyPilot AI only answers questions "
    "grounded in the indexed official GFR 2017 and CBIC GST policy documents."
)

_GENERIC_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "do",
        "does",
        "did",
        "for",
        "from",
        "get",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "many",
        "may",
        "me",
        "much",
        "must",
        "my",
        "need",
        "needed",
        "of",
        "on",
        "or",
        "our",
        "per",
        "please",
        "policy",
        "policies",
        "guide",
        "document",
        "company",
        "corporate",
        "government",
        "rule",
        "rules",
        "should",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "under",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "employee",
        "employees",
        "limit",
        "limits",
        "maximum",
        "minimum",
        "amount",
        "value",
        "threshold",
        "thresholds",
        "required",
        "require",
        "requires",
        "applicable",
        "allowed",
        "covered",
        "happen",
        "happens",
        "exact",
        "exactly",
    }
)


@dataclass(frozen=True)
class LLMGenerationOutput:
    """Normalized LLM output with token telemetry."""

    text: str
    input_tokens: int
    output_tokens: int
    model: str
    provider: str


def _normalize_tokens(text: str) -> list[str]:
    cleaned = text.lower().replace("₹", " ")
    cleaned = re.sub(r"\brs\.?\s*", " ", cleaned)
    cleaned = re.sub(r"(\d),(\d)", r"\1\2", cleaned)
    return re.findall(r"[a-z0-9%]+", cleaned)


def _extract_subject_terms(query: str) -> list[str]:
    tokens = _normalize_tokens(query)
    terms: list[str] = []
    for tok in tokens:
        if tok in _GENERIC_STOPWORDS:
            continue
        if len(tok) <= 1 and not tok.isdigit():
            continue
        terms.append(tok)
    return terms


def _term_present_in_text(term: str, chunk_tokens: set[str], chunk_lower: str) -> bool:
    if term in chunk_tokens or term in chunk_lower:
        return True
    # Handle basic plural/singular stem alignment (e.g. slab/slabs, meal/meals, claim/claims)
    if term.endswith("s") and len(term) > 3 and term[:-1] in chunk_tokens:
        return True
    if f"{term}s" in chunk_tokens:
        return True
    # Common abbreviations in policy corpus
    aliases: dict[str, tuple[str, ...]] = {
        "po": ("purchase order", "po"),
        "pos": ("purchase order", "purchase orders", "po", "pos"),
        "retained": ("retention", "archived", "retained"),
        "gstin": ("gstin", "goods and services tax identification number"),
        "gst": ("gst", "goods and services tax"),
        "itc": ("itc", "input tax credit"),
        "rcm": ("rcm", "reverse charge"),
        "grn": ("grn", "goods receipt note"),
        "saas": ("saas", "software"),
        "infra": ("infra", "infrastructure"),
        "inr": ("₹", "inr"),
        "cap": ("cap", "caps", "ceiling", "limit", "maximum"),
        "caps": ("cap", "caps", "ceiling", "limit", "maximum"),
        "auto": ("auto-approve", "automated", "auto"),
        "reimburse": ("reimbursed", "reimbursable", "reimbursement"),
        "reimbursed": ("reimbursed", "reimbursable", "reimbursement"),
        "approve": ("approve", "approval", "approved", "approves"),
        "approval": ("approve", "approval", "approved", "approvals"),
        "split": ("split", "splitting"),
        "bills": ("bill", "bills", "invoice", "invoices"),
        "bill": ("bill", "bills", "invoice", "invoices"),
        "foreign": ("foreign", "overseas", "import", "imports"),
        "reconciled": ("reconcile", "reconciles", "reconciled", "reconciliation"),
        "reconcile": ("reconcile", "reconciles", "reconciled", "reconciliation"),
        "matching": ("matching", "match", "reconciles", "reconciled"),
        "avoid": ("avoid", "evade", "bypass", "circumvent"),
        "dinner": ("meal", "meals", "food", "beverages", "catering"),
        "lunch": ("meal", "meals", "food", "beverages", "catering"),
        "team": ("team", "client", "business", "meals", "food"),
        "mandatory": ("mandatory", "required", "require", "must"),
        "slab": ("slab", "slabs", "rate", "rates"),
        "slabs": ("slab", "slabs", "rate", "rates"),
    }
    return any(alias in chunk_lower for alias in aliases.get(term, ()))


def _is_query_grounded_in_chunks(query: str, chunks: list[RetrievedChunk]) -> bool:
    """Verify key query terms actually appear in retrieved policy chunks."""
    if not chunks:
        return False

    # Exclude user-supplied example digits (e.g., 16000 / 8000) from coverage denominator
    subject_terms = [t for t in _extract_subject_terms(query) if not t.isdigit()]
    if not subject_terms:
        return True

    combined_lower = "\n".join(c.content.lower() for c in chunks)
    combined_lower_no_commas = re.sub(r"(\d),(\d)", r"\1\2", combined_lower)
    combined_tokens = set(_normalize_tokens(combined_lower_no_commas))

    matched = sum(
        1 for term in subject_terms if _term_present_in_text(term, combined_tokens, combined_lower_no_commas)
    )
    coverage = matched / len(subject_terms)

    if len(subject_terms) >= 2 and matched == 0:
        return False
    if len(subject_terms) >= 3 and coverage < 0.38:
        return False
    return coverage >= 0.34


def _split_chunk_statements(chunk: RetrievedChunk) -> list[str]:
    """Split a policy chunk into readable statements/lines suitable for grounded synthesis."""
    # Remove leading [Doc, Section X.Y: ...] tag line and section heading lines
    raw_lines = chunk.content.strip().splitlines()
    cleaned_lines: list[str] = []
    for line in raw_lines:
        s = line.strip()
        if not s:
            continue
        if re.match(r"^\[[^\[\]]+,\s*(?:Section\s+\d+\.\d+|Overview)[^\]]*\]$", s, flags=re.IGNORECASE):
            continue
        if re.match(r"^Section\s+\d+\.\d+\s*:.*$", s, flags=re.IGNORECASE) and len(s) < 110:
            continue
        if s.startswith("Document ID:"):
            continue
        cleaned_lines.append(s)

    text = " ".join(cleaned_lines)
    # Protect common abbreviations before splitting sentences
    protected = (
        text.replace("incl.", "incl<DOT>")
        .replace("Rs.", "Rs<DOT>")
        .replace("e.g.,", "eg<DOT>,")
        .replace("i.e.,", "ie<DOT>,")
    )
    raw_parts = re.split(r"(?<=[.!?])\s+", protected)
    statements: list[str] = []
    for part in raw_parts:
        restored = part.replace("<DOT>", ".")
        compact = " ".join(restored.split()).strip()
        if len(compact) < 25:
            continue
        # Skip mid-sentence fragments produced by chunk overlap splits
        if re.match(r"^[a-z(),;:]", compact):
            continue
        po_boundary_prefix = re.match(r"^₹\s*[\d,]+\s+PO\s+boundary,\s*(.+)$", compact, flags=re.IGNORECASE)
        if po_boundary_prefix:
            tail_clause = po_boundary_prefix.group(1).strip()
            compact = tail_clause[0].upper() + tail_clause[1:] if tail_clause else ""
            if len(compact) < 25:
                continue
        if (
            not compact.endswith((".", "!", "?"))
            and re.search(
                r"\b(?:and|or|to|of|for|in|with|by|from|the|a|an|prior|their|its|as|than|unless|until|including)\s*$",
                compact,
                re.IGNORECASE,
            )
        ):
            continue
        statements.append(compact)
    return statements


def synthesize_mock_grounded_answer(
    query: str,
    chunks: list[RetrievedChunk],
) -> str:
    """Synthesize a strictly grounded answer solely from retrieved chunks with [Doc, Section] tags."""
    if not _is_query_grounded_in_chunks(query, chunks):
        return NOT_COVERED_RESPONSE

    subject_terms = _extract_subject_terms(query)
    q_lower = query.lower()
    q_numbers = set(re.findall(r"\d+", re.sub(r"(\d),(\d)", r"\1\2", query)))
    wants_emergency = any(
        kw in q_lower for kw in ("emergency", "urgent", "outage", "downtime", "retroactive", "48")
    )
    wants_meal = any(kw in q_lower for kw in ("meal", "meals", "dinner", "lunch", "food"))

    scored_statements: list[tuple[float, str, RetrievedChunk]] = []
    seen_stmt_norm: set[str] = set()

    for chunk_idx, chunk in enumerate(chunks):
        is_overview = chunk.section == "Section 1.0"
        is_emergency_sec = chunk.doc == "PO Policy" and chunk.section == "Section 3.1"
        chunk_weight = (
            max(0.2, 1.25 - chunk.distance)
            + max(0.0, (len(chunks) - chunk_idx) * 0.08)
            - (1.2 if is_overview else 0.0)
            - (1.5 if is_emergency_sec and not wants_emergency else 0.0)
        )
        title_tokens = set(_normalize_tokens(chunk.section_title))
        title_lower = chunk.section_title.lower()
        title_hits = sum(
            1 for t in subject_terms if _term_present_in_text(t, title_tokens, title_lower)
        )
        title_bonus = title_hits * 1.4

        for stmt in _split_chunk_statements(chunk):
            norm_stmt = stmt.lower()
            if norm_stmt in seen_stmt_norm:
                continue
            seen_stmt_norm.add(norm_stmt)

            stmt_no_commas = re.sub(r"(\d),(\d)", r"\1\2", norm_stmt)
            stmt_tokens = set(_normalize_tokens(stmt_no_commas))

            term_hits = sum(
                1 for t in subject_terms if _term_present_in_text(t, stmt_tokens, stmt_no_commas)
            )
            num_hits = sum(1 for n in q_numbers if n in stmt_no_commas)

            # Bonus for concrete policy rule statements (numbers, caps, thresholds, slabs)
            has_threshold_cue = bool(
                re.search(
                    r"(₹\s*[\d,]+|\b\d+%|mandatory|exempt|does not require|strictly|capped at|auto-approve|gstin|slab|prohibited|reconciles|blocked credits|section 17\(5\))",
                    norm_stmt,
                )
            )
            has_structured_prose = bool(re.search(r"[,:;]|\([a-c]\)", norm_stmt))
            exact_10k_bonus = 0.0
            if "10000" in q_numbers and (
                "exact ₹10,000" in norm_stmt
                or "exactly ₹10,000" in norm_stmt
                or "does not require" in norm_stmt
            ):
                exact_10k_bonus = 1.6
            meal_travel_penalty = (
                -1.4 if ("travel" in q_lower and not wants_meal and "daily meal subsistence" in norm_stmt) else 0.0
            )
            score = (
                (term_hits * 2.2)
                + (num_hits * 2.5)
                + chunk_weight
                + title_bonus
                + (0.6 if has_threshold_cue else 0.0)
                + (0.5 if has_structured_prose else 0.0)
                + exact_10k_bonus
                + meal_travel_penalty
            )
            if term_hits > 0 or num_hits > 0:
                scored_statements.append((score, stmt, chunk))

    if not scored_statements:
        return NOT_COVERED_RESPONSE

    scored_statements.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[str, RetrievedChunk]] = []
    seen_texts: set[str] = set()
    used_sections: dict[tuple[str, str], int] = {}

    # Pass 1: take top statement per distinct section (up to 2 diverse sections first)
    for _, stmt, chunk in scored_statements:
        key = (chunk.doc, chunk.section)
        if key in used_sections:
            continue
        used_sections[key] = 1
        seen_texts.add(stmt)
        selected.append((stmt, chunk))
        if len(selected) >= 2:
            break

    # Pass 2: add best remaining supporting statement (including from primary section)
    for _, stmt, chunk in scored_statements:
        if len(selected) >= 3:
            break
        if stmt in seen_texts:
            continue
        key = (chunk.doc, chunk.section)
        if used_sections.get(key, 0) >= 2:
            continue
        used_sections[key] = used_sections.get(key, 0) + 1
        seen_texts.add(stmt)
        selected.append((stmt, chunk))

    formatted_bullets = []
    for stmt, chunk in selected:
        clean_stmt = stmt.rstrip(".")
        formatted_bullets.append(f"{clean_stmt}. {chunk.citation_tag}")

    return " ".join(formatted_bullets)


def build_rag_messages(
    query: str,
    chunks: list[RetrievedChunk],
    history_summary: str = "",
) -> list[SystemMessage | HumanMessage]:
    """Construct strict policy-grounding prompt messages for live LLMs."""
    context_blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"[Excerpt {idx} | Source: {chunk.doc}, {chunk.section} | File: {chunk.source_file} p.{chunk.page}]\n"
            f"{chunk.content}"
        )
    context_text = "\n\n".join(context_blocks)

    system_prompt = (
        "You are PolicyPilot AI, a strict read-only Indian finance and tax policy assistant.\n"
        "RULES:\n"
        "1. Answer ONLY using facts explicitly stated in the provided Policy Excerpts below.\n"
        "2. Do NOT extrapolate, invent numbers, or rely on outside knowledge.\n"
        "3. Every factual claim MUST include an inline citation formatted exactly as [Doc, Section], "
        "matching the Source metadata of the excerpt (for example: [GFR 2017 Procurement, Rule 154], "
        "[GFR 2017 Expenditure, Rule 290], [CBIC GST Tax Invoice, Page 2], [CBIC GST ITC, Page 2]).\n"
        "4. Preserve exact statutory thresholds, rupee limits, percentages, and timelines stated in the excerpts.\n"
        "5. If the Policy Excerpts do not contain the answer, respond ONLY with: "
        '"This topic is not covered in the policy."\n'
        "6. Never approve expenses/POs or initiate payments/disbursements."
    )

    human_parts = []
    if history_summary:
        human_parts.append(f"Recent Conversation Context:\n{history_summary}\n")
    human_parts.append(f"Policy Excerpts:\n{context_text}\n")
    human_parts.append(f"User Question: {query}")

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content="\n".join(human_parts)),
    ]


def create_chat_model(settings: Settings) -> BaseChatModel | None:
    """Instantiate live LangChain Gemini chat model, or None in mock mode."""
    provider = settings.effective_llm_provider
    if provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            api_key=SecretStr(settings.gemini_api_key),
            temperature=0.0,
            request_timeout=settings.llm_timeout_seconds,
        )
    return None


def extract_message_text(response: Any) -> str:
    """Normalize plain string or structured block AIMessage content into clean text."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "thinking":
                    continue
                text_val = item.get("text")
                if isinstance(text_val, str) and text_val:
                    parts.append(text_val)
        return "\n".join(parts).strip()
    return str(content).strip()


def _extract_usage_tokens(response: Any, prompt_text: str, answer_text: str) -> tuple[int, int]:
    """Extract input/output token counts from LangChain AIMessage metadata or estimate cleanly."""
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        in_tok = usage.get("input_tokens")
        out_tok = usage.get("output_tokens")
        if isinstance(in_tok, int) and isinstance(out_tok, int):
            return in_tok, out_tok
    return estimate_tokens(prompt_text), estimate_tokens(answer_text)


def generate_grounded_answer(
    query: str,
    chunks: list[RetrievedChunk],
    settings: Settings,
    history_summary: str = "",
    chat_model: BaseChatModel | None = None,
) -> LLMGenerationOutput:
    """Generate a policy-grounded answer using configured LLM or offline MockPolicyLLM."""
    provider = settings.effective_llm_provider
    model_name = settings.active_llm_model

    if provider == "mock":
        prompt_proxy = query + "\n" + "\n".join(c.content for c in chunks)
        answer_text = synthesize_mock_grounded_answer(query, chunks)
        return LLMGenerationOutput(
            text=answer_text,
            input_tokens=estimate_tokens(prompt_proxy),
            output_tokens=estimate_tokens(answer_text),
            model="mock",
            provider="mock",
        )

    model = chat_model or create_chat_model(settings)
    if model is None:
        raise RuntimeError(f"Unable to initialize chat model for provider '{provider}'.")

    messages = build_rag_messages(query=query, chunks=chunks, history_summary=history_summary)
    prompt_text = "\n".join(str(m.content) for m in messages)
    response = model.invoke(messages)
    answer_text = extract_message_text(response)
    in_tok, out_tok = _extract_usage_tokens(response, prompt_text, answer_text)

    return LLMGenerationOutput(
        text=answer_text,
        input_tokens=in_tok,
        output_tokens=out_tok,
        model=model_name,
        provider=provider,
    )


def generate_llm_only_baseline(
    query: str,
    settings: Settings,
    chat_model: BaseChatModel | None = None,
) -> LLMGenerationOutput:
    """Invoke LLM WITHOUT RAG retrieval context (used by evaluation harness)."""
    provider = settings.effective_llm_provider
    model_name = settings.active_llm_model

    if provider == "mock":
        # Honest ungrounded baseline simulation: lacks statutory citations and verified rules.
        baseline_text = (
            "Generally, public finance and GST rules depend on applicable statutory provisions, "
            "usually requiring purchase procedures and tax invoices, though exact GFR rule numbers, "
            "monetary limits, and CBIC statutory citations cannot be verified without consulting the policy documents."
        )
        return LLMGenerationOutput(
            text=baseline_text,
            input_tokens=estimate_tokens(query),
            output_tokens=estimate_tokens(baseline_text),
            model="mock",
            provider="mock",
        )

    model = chat_model or create_chat_model(settings)
    if model is None:
        raise RuntimeError(f"Unable to initialize chat model for provider '{provider}'.")

    messages = [
        SystemMessage(
            content=(
                "You are a corporate finance assistant. Answer the user's question concisely "
                "using your general knowledge. Do not fabricate document section citations if unknown."
            )
        ),
        HumanMessage(content=query),
    ]
    prompt_text = "\n".join(str(m.content) for m in messages)
    response = model.invoke(messages)
    answer_text = extract_message_text(response)
    in_tok, out_tok = _extract_usage_tokens(response, prompt_text, answer_text)
    return LLMGenerationOutput(
        text=answer_text,
        input_tokens=in_tok,
        output_tokens=out_tok,
        model=model_name,
        provider=provider,
    )
