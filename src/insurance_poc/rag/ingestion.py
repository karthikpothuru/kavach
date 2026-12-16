"""Build, verify and report a complete ephemeral policy index."""

import hashlib
import json
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from time import perf_counter

from langchain_core.documents import Document

from insurance_poc.config import Settings
from insurance_poc.exceptions import DatasetError, IngestionError, ProviderError
from insurance_poc.providers.embeddings import EmbeddingProvider, unit_vectors
from insurance_poc.providers.vector_store import VectorRepository, create_repository
from insurance_poc.rag.chunking import SCHEMA_VERSION, build_chunks
from insurance_poc.rag.dataset import read_source, transform
from insurance_poc.rag.policy_pdf import load_policy_pdfs


@dataclass
class IngestionReport:
    vector_provider: str
    embedding_provider: str
    embedding_model: str
    fingerprint: str | None = None
    source_fingerprint: str | None = None
    ingestion_source: str = "csv"
    chunking_strategy: str | None = None
    configured_chunk_size: int | None = None
    configured_chunk_overlap: int | None = None
    source_pdf_count: int = 0
    extracted_page_count: int = 0
    logical_section_count: int = 0
    generated_chunk_count: int = 0
    failed_chunk_count: int = 0
    pdf_extraction_seconds: float = 0.0
    chunking_seconds: float = 0.0
    source_count: int = 0
    validated_count: int = 0
    embedded_count: int = 0
    indexed_count: int = 0
    dimensions: int | None = None
    failed_records: int = 0
    validation_seconds: float = 0.0
    embedding_seconds: float = 0.0
    indexing_seconds: float = 0.0
    total_seconds: float = 0.0
    ready: bool = False
    failure: str | None = None
    ephemeral: bool = True
    distance_metric: str = "cosine"
    normalize_embeddings: bool = True
    index_schema_version: int = 1
    created_at: str | None = None

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


class Ingestion:
    def __init__(self, settings: Settings, embedding: EmbeddingProvider, factory=create_repository):
        self.settings = settings
        self.embedding = embedding
        self.factory = factory
        self.repository: VectorRepository | None = None
        self.documents: tuple[Document, ...] = ()
        self.policies: tuple[Document, ...] = ()
        self.report = IngestionReport(
            settings.vector_store.provider,
            embedding.provider,
            embedding.model,
        )
        self._lock = RLock()

    def run(self) -> VectorRepository:
        with self._lock:
            if self.repository is None:
                self._build()
            return self.repository

    def _build(self) -> None:
        config = self.settings.embedding
        report = self.report = IngestionReport(
            self.settings.vector_store.provider,
            self.embedding.provider,
            self.embedding.model,
            distance_metric=self.settings.vector_store.distance_metric,
            normalize_embeddings=config.normalize_embeddings,
            ingestion_source=self.settings.ingestion.source,
        )
        start = perf_counter()
        staging = None
        try:
            source = read_source(self.settings.dataset.path)
            report.fingerprint, report.source_count = source.fingerprint, source.count
            policies = transform(source)
            report.validated_count = len(policies)
            report.validation_seconds = perf_counter() - start
            if report.ingestion_source == "pdf":
                docs = self._pdf_documents(policies, report)
            else:
                docs = policies
                report.source_fingerprint = hashlib.sha256(
                    f"csv:1:{source.fingerprint}".encode()
                ).hexdigest()

            embedding_start = perf_counter()
            try:
                expected = None if config.dimensions == "auto" else config.dimensions
                probe = unit_vectors([self.embedding.embed_query("insurance policy")], expected)
                report.dimensions = probe.shape[1]
                vectors = []
                for offset in range(0, len(docs), config.batch_size):
                    batch = docs[offset : offset + config.batch_size]
                    matrix = unit_vectors(
                        self.embedding.embed_documents([doc.page_content for doc in batch]),
                        report.dimensions,
                    )
                    if len(matrix) != len(batch):
                        raise IngestionError("Embedding provider returned a partial batch.")
                    vectors.extend(matrix)
                    report.embedded_count = len(vectors)
            finally:
                report.embedding_seconds = perf_counter() - embedding_start
            index_start = perf_counter()
            staging = self.factory(self.settings.vector_store, report.dimensions)
            staging.initialize()
            indexed = []
            for offset in range(0, len(docs), 1000):
                batch = docs[offset : offset + 1000]
                staging.add_documents(batch, vectors[offset : offset + len(batch)])
                indexed.extend(staging.get_by_ids([doc.id for doc in batch]))
            report.indexed_count = staging.count()
            if report.indexed_count != len(docs) or indexed != docs:
                raise IngestionError("Index count, policy IDs or stored content did not validate.")
            report.indexing_seconds = perf_counter() - index_start
            self.repository = staging
            self.documents = tuple(indexed)
            self.policies = tuple(policies)
            report.created_at = datetime.now(UTC).isoformat()
            report.ready = True
        except Exception as error:
            report.failure = type(error).__name__
            report.failed_records = report.source_count
            report.failed_chunk_count = report.generated_chunk_count
            if staging is not None:
                with suppress(Exception):
                    staging.close()
            report.indexed_count = 0
            if isinstance(error, (DatasetError, IngestionError, ProviderError)):
                raise
            raise IngestionError("Could not build the ephemeral policy index.") from None
        finally:
            report.total_seconds = perf_counter() - start

    def _pdf_documents(self, policies, report):
        config = self.settings.ingestion
        chunking = config.chunking
        report.chunking_strategy = chunking.strategy
        report.configured_chunk_size = chunking.chunk_size
        report.configured_chunk_overlap = chunking.chunk_overlap
        started = perf_counter()
        try:
            pdfs = list(load_policy_pdfs(config.pdf_root, policies))
        finally:
            report.pdf_extraction_seconds = perf_counter() - started
        report.source_pdf_count = len(pdfs)
        report.extracted_page_count = sum(len(pdf.pages) for pdf in pdfs)
        report.logical_section_count = sum(len(pdf.sections) for pdf in pdfs)
        by_path = {f"{doc.metadata['policy_type']}/{doc.id}.pdf": doc for doc in policies}
        started = perf_counter()
        try:
            chunks = [
                chunk
                for pdf in pdfs
                for chunk in build_chunks(by_path[pdf.source_file], pdf, chunking, self.embedding)
            ]
        finally:
            report.chunking_seconds = perf_counter() - started
        report.generated_chunk_count = len(chunks)
        identity = {
            "schema_version": SCHEMA_VERSION,
            "source": config.source,
            "manifest": report.fingerprint,
            "chunking": chunking.model_dump(),
            "pdfs": [(pdf.source_file, pdf.digest) for pdf in pdfs],
            "layout": [
                (chunk.id, hashlib.sha256(chunk.page_content.encode()).hexdigest())
                for chunk in chunks
            ],
        }
        report.source_fingerprint = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return chunks

    def close(self) -> None:
        with self._lock:
            if self.repository is not None:
                self.repository.close()
                self.repository = None
                self.documents = ()
                self.policies = ()
                self.report.ready = False
