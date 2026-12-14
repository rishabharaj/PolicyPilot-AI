"""End-to-end ChromaDB ingestion CLI and library helpers."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import chromadb
from langchain_chroma import Chroma

from src.config import Settings, get_settings
from src.ingestion.embeddings import LocalPolicyEmbeddings, create_embeddings
from src.ingestion.pdf_loader import load_and_chunk_policies
from src.logging_config import configure_logging

logger = logging.getLogger("policypilot.ingestion.ingest")


@dataclass(frozen=True)
class IngestionResult:
    """Summary of completed policy corpus indexing."""

    collection_name: str
    embedding_provider: str
    embedding_model: str
    chunk_count: int
    source_files: list[str]
    corpus_hash: str


def compute_corpus_hash(policies_dir: Path) -> str:
    """Compute a deterministic SHA-256 hash across all policy PDFs in policies_dir."""
    if not policies_dir.exists():
        return "missing"
    pdf_files = sorted(policies_dir.glob("*.pdf"))
    if not pdf_files:
        return "empty"

    hasher = hashlib.sha256()
    for pdf_path in pdf_files:
        hasher.update(pdf_path.name.encode("utf-8"))
        hasher.update(pdf_path.read_bytes())
    return hasher.hexdigest()


def _manifest_path(settings: Settings, collection_name: str) -> Path:
    return settings.chroma_dir / f"{collection_name}_manifest.json"


def read_ingestion_manifest(settings: Settings) -> dict[str, object] | None:
    """Read persisted ingestion manifest for the active embedding provider if present."""
    collection_name = settings.get_chroma_collection_name()
    path = _manifest_path(settings, collection_name)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def ingest_policies(
    settings: Settings | None = None,
    reset_collection: bool = True,
) -> IngestionResult:
    """Parse policy PDFs, compute embeddings, and index chunks into ChromaDB."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    chunks = load_and_chunk_policies(
        policies_dir=cfg.policies_dir,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    corpus_hash = compute_corpus_hash(cfg.policies_dir)
    provider = cfg.effective_embedding_provider
    collection_name = cfg.get_chroma_collection_name(provider)

    embeddings = create_embeddings(cfg)
    if isinstance(embeddings, LocalPolicyEmbeddings):
        embeddings.fit([doc.page_content for doc in chunks])

    cfg.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(cfg.chroma_dir))

    if reset_collection:
        existing = {c.name for c in client.list_collections()}
        if collection_name in existing:
            client.delete_collection(name=collection_name)
            logger.info("Deleted existing Chroma collection '%s' for clean re-index", collection_name)

    vector_store = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )

    ids = [
        f"{doc.metadata['source_file']}::p{doc.metadata['page']}::c{doc.metadata['chunk_index']}"
        for doc in chunks
    ]
    batch_size = 80
    for start in range(0, len(chunks), batch_size):
        vector_store.add_documents(
            documents=chunks[start : start + batch_size],
            ids=ids[start : start + batch_size],
        )

    source_files = sorted({str(doc.metadata["source_file"]) for doc in chunks})
    result = IngestionResult(
        collection_name=collection_name,
        embedding_provider=provider,
        embedding_model=cfg.active_embedding_model,
        chunk_count=len(chunks),
        source_files=source_files,
        corpus_hash=corpus_hash,
    )

    _manifest_path(cfg, collection_name).write_text(
        json.dumps(asdict(result), indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Indexed %d chunks into Chroma collection '%s' (corpus_hash=%s)",
        result.chunk_count,
        result.collection_name,
        result.corpus_hash[:12],
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest corporate policy PDFs into ChromaDB.")
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Do not delete existing collection before indexing.",
    )
    args = parser.parse_args()

    result = ingest_policies(reset_collection=not args.no_reset)
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
