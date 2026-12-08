"""PyMuPDF-based section-aware PDF parser and text chunker for policy documents."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger("policypilot.ingestion.pdf_loader")

DOC_NAME_MAP: dict[str, str] = {
    "expense_policy.pdf": "Expense Policy",
    "gst_guide.pdf": "GST Guide",
    "po_policy.pdf": "PO Policy",
}

_SECTION_HEADING_RE = re.compile(r"^(Section\s+\d+\.\d+)(?:\s*:\s*(.+))?$", re.IGNORECASE)

_HEADER_FOOTER_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^SpendFlow AI\s+—\s+Corporate .*$", re.IGNORECASE),
    re.compile(r"^POL-[A-Z]+-\d+\s+\(v[\d.]+\)$", re.IGNORECASE),
    re.compile(r"^PolicyPilot AI\s*\|\s*SpendFlow AI Corporate Policy Corpus.*$", re.IGNORECASE),
    re.compile(r"^Page\s+\d+$", re.IGNORECASE),
)


def resolve_doc_name(pdf_path: Path) -> str:
    """Resolve human-readable policy document name from PDF filename."""
    key = pdf_path.name.lower()
    if key in DOC_NAME_MAP:
        return DOC_NAME_MAP[key]
    stem = pdf_path.stem.replace("_", " ").replace("-", " ").strip()
    return stem.title() or pdf_path.name


def _clean_page_lines(raw_text: str) -> list[str]:
    """Strip repetitive header/footer chrome lines while preserving content lines."""
    cleaned: list[str] = []
    for raw_line in raw_text.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        if any(pattern.match(line) for pattern in _HEADER_FOOTER_NOISE_PATTERNS):
            continue
        cleaned.append(line)
    return cleaned


def load_policy_sections(policies_dir: Path) -> list[Document]:
    """Extract section-level Documents from all PDF files in policies_dir."""
    if not policies_dir.exists():
        raise FileNotFoundError(f"Policies directory does not exist: {policies_dir}")

    pdf_files = sorted(policies_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No policy PDF files found in: {policies_dir}")

    section_docs: list[Document] = []

    for pdf_path in pdf_files:
        doc_name = resolve_doc_name(pdf_path)
        current_section = "Section 1.0"
        current_section_title = "Overview"

        with pymupdf.open(pdf_path) as pdf_doc:
            for page_idx in range(len(pdf_doc)):
                page_num = page_idx + 1
                raw_text = str(pdf_doc[page_idx].get_text("text"))
                lines = _clean_page_lines(raw_text)
                if not lines:
                    continue

                buckets: list[tuple[str, str, list[str]]] = []
                active_lines: list[str] = []

                for line in lines:
                    match = _SECTION_HEADING_RE.match(line)
                    if match:
                        if active_lines:
                            buckets.append((current_section, current_section_title, active_lines))
                            active_lines = []
                        sec_num = match.group(1).strip()
                        # Normalize capitalization to "Section X.Y"
                        sec_num = re.sub(r"^section", "Section", sec_num, flags=re.IGNORECASE)
                        sec_title = (match.group(2) or "").strip()
                        current_section = sec_num
                        current_section_title = (
                            f"{sec_num}: {sec_title}" if sec_title else sec_num
                        )
                        active_lines.append(current_section_title)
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

        logger.info("Parsed %s into %d page-section blocks", pdf_path.name, len(section_docs))

    return section_docs


def load_and_chunk_policies(
    policies_dir: Path,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Load policy PDFs with PyMuPDF and split into metadata-preserving chunks."""
    section_docs = load_policy_sections(policies_dir)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []
    for idx, doc_item in enumerate(splitter.split_documents(section_docs)):
        meta = dict(doc_item.metadata)
        doc_label = str(meta.get("doc", "Policy"))
        section_title = str(meta.get("section_title", meta.get("section", "Section 1.0")))
        content = doc_item.page_content.strip()
        if not content.startswith(section_title) and not content.startswith(f"[{doc_label}"):
            content = f"[{doc_label}, {section_title}]\n{content}"
        meta["chunk_index"] = idx
        chunks.append(Document(page_content=content, metadata=meta))

    logger.info(
        "Created %d chunks (chunk_size=%d, chunk_overlap=%d) from %s",
        len(chunks),
        chunk_size,
        chunk_overlap,
        policies_dir,
    )
    return chunks
