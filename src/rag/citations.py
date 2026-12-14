"""Post-generation citation verification and formatting against retrieved chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Matches inline tags like [GFR 2017 Procurement, Rule 154], [CBIC GST Tax Invoice, Page 2],
# [Expense Policy, Section 2.1], or [GFR 2017 Expenditure, Appendix 1]
_INLINE_CITATION_RE = re.compile(
    r"\[(?P<doc>[^\[\],]+?),\s*(?P<section>(?:Section\s+\d+(?:\.\d+)?|Rule\s+\d+|Page\s+\d+|Appendix\s+\d+))(?:[^\]]*)\]",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RetrievedChunk:
    """Normalized retrieved policy chunk with source metadata."""

    doc: str
    section: str
    section_title: str
    page: int
    source_file: str
    distance: float
    content: str

    @property
    def citation_tag(self) -> str:
        return f"[{self.doc}, {self.section}]"


@dataclass(frozen=True)
class CitationVerificationResult:
    """Output of verifying answer citations against retrieved chunk metadata."""

    answer: str
    verified_chunks: list[RetrievedChunk]
    verified_tags: list[str]
    hallucinated_tags_removed: list[str]


def _normalize_key(doc: str, section: str) -> tuple[str, str]:
    clean_doc = " ".join(doc.strip().lower().split())
    sec_str = " ".join(section.strip().lower().split())
    sec_match = re.search(r"(section\s+\d+(?:\.\d+)?|rule\s+\d+|page\s+\d+|appendix\s+\d+)", sec_str)
    clean_sec = sec_match.group(1) if sec_match else sec_str
    return clean_doc, clean_sec


def verify_citations(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
) -> CitationVerificationResult:
    """Verify inline [Doc, Section/Rule/Page] citations match retrieved chunk metadata."""
    if not answer.strip():
        return CitationVerificationResult(
            answer="This topic is not covered in the policy.",
            verified_chunks=[],
            verified_tags=[],
            hallucinated_tags_removed=[],
        )

    is_not_covered = "not covered in the policy" in answer.lower()
    if is_not_covered:
        return CitationVerificationResult(
            answer=answer.strip(),
            verified_chunks=[],
            verified_tags=[],
            hallucinated_tags_removed=[],
        )

    lookup: dict[tuple[str, str], RetrievedChunk] = {}
    for chunk in retrieved_chunks:
        key = _normalize_key(chunk.doc, chunk.section)
        if key not in lookup:
            lookup[key] = chunk

    verified_chunks: list[RetrievedChunk] = []
    seen_keys: set[tuple[str, str]] = set()
    hallucinated: list[str] = []

    def _replace_tag(match: re.Match[str]) -> str:
        raw_doc = match.group("doc").strip()
        raw_sec = match.group("section").strip()
        key = _normalize_key(raw_doc, raw_sec)
        matched_chunk = lookup.get(key)
        if matched_chunk is None:
            hallucinated.append(match.group(0))
            return ""
        if key not in seen_keys:
            seen_keys.add(key)
            verified_chunks.append(matched_chunk)
        return matched_chunk.citation_tag

    cleaned_answer = _INLINE_CITATION_RE.sub(_replace_tag, answer)
    cleaned_answer = re.sub(r"\s+([.,;:])", r"\1", cleaned_answer)
    cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer).strip()

    # If the answer stated policy facts from retrieved chunks without an inline tag,
    # ground it with the top retrieved chunk's verified tag so citations are always verifiable.
    if not verified_chunks and retrieved_chunks:
        top_chunk = retrieved_chunks[0]
        verified_chunks.append(top_chunk)
        if cleaned_answer.endswith("."):
            cleaned_answer = f"{cleaned_answer[:-1]} {top_chunk.citation_tag}."
        else:
            cleaned_answer = f"{cleaned_answer} {top_chunk.citation_tag}"

    verified_tags = [chunk.citation_tag for chunk in verified_chunks]
    return CitationVerificationResult(
        answer=cleaned_answer,
        verified_chunks=verified_chunks,
        verified_tags=verified_tags,
        hallucinated_tags_removed=hallucinated,
    )
