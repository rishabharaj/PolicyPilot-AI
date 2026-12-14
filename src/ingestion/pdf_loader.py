"""PyMuPDF-based column-aware and rule/section-aware PDF parser for official finance documents."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger("policypilot.ingestion.pdf_loader")

DOC_NAME_MAP: dict[str, str] = {
    "gfr2017_expenditure_rules.pdf": "GFR 2017 Expenditure",
    "gfr2017_procurement_rules.pdf": "GFR 2017 Procurement",
    "cbic_gst_tax_invoice.pdf": "CBIC GST Tax Invoice",
    "cbic_gst_input_tax_credit.pdf": "CBIC GST ITC",
    "cbic_gst_registration.pdf": "CBIC GST Registration",
    "cbic_gst_reverse_charge.pdf": "CBIC GST Reverse Charge",
    "cbic_gst_igst_act.pdf": "CBIC IGST Act",
}

_SECTION_HEADING_RE = re.compile(r"^(Section\s+\d+\.\d+)(?:\s*:\s*(.+))?$", re.IGNORECASE)
_RULE_ALONE_RE = re.compile(r"^Rule\s+(\d+)\.?$", re.IGNORECASE)
_RULE_WITH_TITLE_RE = re.compile(
    r"^Rule\s+(\d+)\.?\s+(?:\(\d+\)\s+)?(?!above\b|below\b|of\b|to\b|under\b|for\b|shall\b|in\b|may\b|and\b|or\b|read\b)([A-Z\"(][^\n]{2,90})$"
)
_APPENDIX_RE = re.compile(r"^APPENDIX\s*[–\-]?\s*(\d+)\b", re.IGNORECASE)

_HEADER_FOOTER_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^Chapter\s*[–\-]\s*\d+\s*$", re.IGNORECASE),
    re.compile(r"^GENERAL FINANCIAL RULES\s+2017\s*$", re.IGNORECASE),
    re.compile(r"^Ministry of Finance\s*$", re.IGNORECASE),
    re.compile(r"^Department of Expenditure\s*$", re.IGNORECASE),
    re.compile(r"^\(GOODS AND SERVICES TAX\)\s*$", re.IGNORECASE),
    re.compile(r"^GST\s*$", re.IGNORECASE),
    re.compile(r"^GST FLYERS\s*$", re.IGNORECASE),
    re.compile(r"^GST\s*\(Goods and Services Tax\)\s*$", re.IGNORECASE),
    re.compile(r"^Directorate General of Taxpayer Services\s*$", re.IGNORECASE),
    re.compile(r"^CENTRAL BOARD OF (?:INDIRECT TAXES|EXCISE)\s*&\s*CUSTOMS\s*$", re.IGNORECASE),
    re.compile(r"^www\.cb[ie]c\.gov\.in\s*$", re.IGNORECASE),
    re.compile(r"^Follow us on:\s*$", re.IGNORECASE),
    re.compile(r"^cbicindia\s*$", re.IGNORECASE),
    re.compile(r"^@CBIC_India\s*$", re.IGNORECASE),
    re.compile(r"^Prepared by:\s*National Academy of Customs.*$", re.IGNORECASE),
    re.compile(r"^\*{3,}\s*$"),
    re.compile(r"^Page\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"^\d{1,3}\s*$"),
)


def resolve_doc_name(pdf_path: Path) -> str:
    """Resolve human-readable document name from PDF filename."""
    key = pdf_path.name.lower()
    if key in DOC_NAME_MAP:
        return DOC_NAME_MAP[key]
    stem = pdf_path.stem.replace("_", " ").replace("-", " ").strip()
    return stem.title() or pdf_path.name


def _extract_page_text(page: pymupdf.Page) -> str:
    """Extract page text in reading order, handling two-column layouts such as GFR 2017."""
    text_blocks = [
        (float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4]))
        for b in page.get_text("blocks")
        if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
    ]
    if not text_blocks:
        return str(page.get_text("text", sort=True))

    mid = float(page.rect.width) / 2.0
    left = [b for b in text_blocks if (b[0] + b[2]) / 2.0 < mid and b[2] <= mid + 14.0]
    right = [b for b in text_blocks if (b[0] + b[2]) / 2.0 >= mid and b[0] >= mid - 14.0]
    spanning = [b for b in text_blocks if b[0] < mid - 16.0 and b[2] > mid + 16.0]

    is_two_column = (
        len(left) >= 2
        and len(right) >= 2
        and len(spanning) <= max(2, len(text_blocks) // 5)
    )
    if is_two_column:
        left.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))
        right.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))
        # Keep top spanning headings before columns and bottom footers after columns
        top_span = sorted(
            [b for b in spanning if b[1] < 80.0],
            key=lambda b: round(b[1], 1),
        )
        bot_span = sorted(
            [b for b in spanning if b[1] >= 80.0],
            key=lambda b: round(b[1], 1),
        )
        ordered = top_span + left + right + bot_span
        return "\n".join(b[4].strip() for b in ordered)

    return str(page.get_text("text", sort=True))


def _clean_page_lines(raw_text: str) -> list[str]:
    """Strip repetitive portal chrome and standalone page numbers while keeping content lines."""
    cleaned: list[str] = []
    for raw_line in raw_text.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        if any(pattern.match(line) for pattern in _HEADER_FOOTER_NOISE_PATTERNS):
            continue
        cleaned.append(line)
    return cleaned


def _detect_heading(
    line: str,
    next_line: str | None,
) -> tuple[str, str] | None:
    """Detect Section X.Y, GFR Rule N, or Appendix N heading lines."""
    sec_m = _SECTION_HEADING_RE.match(line)
    if sec_m:
        sec_num = re.sub(r"^section", "Section", sec_m.group(1).strip(), flags=re.IGNORECASE)
        sec_title = (sec_m.group(2) or "").strip()
        return sec_num, (f"{sec_num}: {sec_title}" if sec_title else sec_num)

    rule_alone = _RULE_ALONE_RE.match(line)
    if rule_alone:
        rule_id = f"Rule {rule_alone.group(1)}"
        title_snippet = (next_line or "").strip()
        if title_snippet and not _RULE_ALONE_RE.match(title_snippet):
            short_title = title_snippet.split(".")[0][:65].strip()
            return rule_id, (f"{rule_id}: {short_title}" if short_title else rule_id)
        return rule_id, rule_id

    rule_title = _RULE_WITH_TITLE_RE.match(line)
    if rule_title:
        rule_id = f"Rule {rule_title.group(1)}"
        short_title = rule_title.group(2).split(".")[0][:65].strip()
        return rule_id, (f"{rule_id}: {short_title}" if short_title else rule_id)

    app_m = _APPENDIX_RE.match(line)
    if app_m:
        app_id = f"Appendix {app_m.group(1)}"
        return app_id, app_id

    return None


def load_policy_sections(policies_dir: Path) -> list[Document]:
    """Extract section/rule/page-level Documents from all PDF files in policies_dir."""
    if not policies_dir.exists():
        raise FileNotFoundError(f"Policies directory does not exist: {policies_dir}")

    pdf_files = sorted(policies_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No policy PDF files found in: {policies_dir}")

    section_docs: list[Document] = []

    for pdf_path in pdf_files:
        doc_name = resolve_doc_name(pdf_path)
        has_structured_headings = False
        parsed_pages: list[tuple[int, list[str]]] = []

        with pymupdf.open(pdf_path) as pdf_doc:
            for page_idx in range(len(pdf_doc)):
                page_num = page_idx + 1
                raw_text = _extract_page_text(pdf_doc[page_idx])
                lines = _clean_page_lines(raw_text)
                if not lines:
                    continue
                parsed_pages.append((page_num, lines))
                for idx, line in enumerate(lines):
                    nxt = lines[idx + 1] if idx + 1 < len(lines) else None
                    if _detect_heading(line, nxt) is not None:
                        has_structured_headings = True
                        break

        if not has_structured_headings:
            # Prose/brochure PDFs (e.g., CBIC GST Flyers): emit exact per-page grounded buckets
            for page_num, lines in parsed_pages:
                body = "\n".join(lines).strip()
                if not body:
                    continue
                page_sec = f"Page {page_num}"
                section_docs.append(
                    Document(
                        page_content=body,
                        metadata={
                            "doc": doc_name,
                            "section": page_sec,
                            "section_title": f"{doc_name} ({page_sec})",
                            "page": page_num,
                            "source_file": pdf_path.name,
                        },
                    )
                )
        else:
            current_section = "Page 1"
            current_section_title = f"{doc_name} (Overview)"
            for page_num, lines in parsed_pages:
                buckets: list[tuple[str, str, list[str]]] = []
                active_lines: list[str] = []

                for idx, line in enumerate(lines):
                    nxt = lines[idx + 1] if idx + 1 < len(lines) else None
                    detected = _detect_heading(line, nxt)
                    if detected is not None:
                        if active_lines:
                            buckets.append((current_section, current_section_title, active_lines))
                            active_lines = []
                        current_section, current_section_title = detected
                        active_lines.append(line)
                    else:
                        active_lines.append(line)

                if active_lines:
                    buckets.append((current_section, current_section_title, active_lines))

                for sec_id, sec_full, sec_lines in buckets:
                    body = "\n".join(sec_lines).strip()
                    if not body:
                        continue
                    section_docs.append(
                        Document(
                            page_content=body,
                            metadata={
                                "doc": doc_name,
                                "section": sec_id,
                                "section_title": sec_full,
                                "page": page_num,
                                "source_file": pdf_path.name,
                            },
                        )
                    )

        logger.info("Parsed %s into %d structured blocks", pdf_path.name, len(section_docs))

    return section_docs


def load_and_chunk_policies(
    policies_dir: Path,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Load official PDFs with PyMuPDF and split into metadata-preserving chunks."""
    section_docs = load_policy_sections(policies_dir)

    chunks: list[Document] = []
    chunk_counter = 0
    for sec_doc in section_docs:
        meta_base = dict(sec_doc.metadata)
        doc_label = str(meta_base.get("doc", "Policy"))
        section_id = str(meta_base.get("section", "Page 1"))
        prefix = f"[{doc_label}, {section_id}]\n"
        raw_text = sec_doc.page_content.strip()
        needs_prefix = not raw_text.startswith(f"[{doc_label}")
        body_budget = max(120, chunk_size - len(prefix))
        eff_size = body_budget if (needs_prefix or len(raw_text) > chunk_size) else chunk_size
        eff_overlap = min(chunk_overlap, max(0, eff_size - 50))
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=eff_size,
            chunk_overlap=eff_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        for doc_item in splitter.split_documents([sec_doc]):
            meta = dict(doc_item.metadata)
            content = doc_item.page_content.strip()
            if not content.startswith(f"[{doc_label}"):
                content = f"{prefix}{content}"
            if len(content) > chunk_size:
                content = content[:chunk_size].rstrip()
            meta["chunk_index"] = chunk_counter
            chunk_counter += 1
            chunks.append(Document(page_content=content, metadata=meta))

    logger.info(
        "Created %d chunks (chunk_size=%d, chunk_overlap=%d) from %s",
        len(chunks),
        chunk_size,
        chunk_overlap,
        policies_dir,
    )
    return chunks


@dataclass(frozen=True)
class PolicyFileMetadata:
    """Actual PDF metadata read directly from disk via PyMuPDF."""

    doc: str
    source_file: str
    pages: int
    size_bytes: int


def get_policy_files_metadata(policies_dir: Path) -> list[PolicyFileMetadata]:
    """Inspect actual PDF files on disk and return document name, page count, and byte size."""
    if not policies_dir.exists():
        return []

    records: list[PolicyFileMetadata] = []
    for pdf_path in sorted(policies_dir.glob("*.pdf")):
        with pymupdf.open(pdf_path) as pdf_doc:
            page_count = len(pdf_doc)
        records.append(
            PolicyFileMetadata(
                doc=resolve_doc_name(pdf_path),
                source_file=pdf_path.name,
                pages=page_count,
                size_bytes=pdf_path.stat().st_size,
            )
        )
    return records
