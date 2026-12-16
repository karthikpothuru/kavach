"""Application composition and startup validation."""

import logging
import sqlite3
from contextlib import ExitStack
from time import perf_counter

from insurance_poc.application_service import ApplicationService
from insurance_poc.config import Settings
from insurance_poc.exceptions import ApplicationError
from insurance_poc.memory import InMemoryRepository, ProfileLock, SQLiteMemory
from insurance_poc.orchestrator import Orchestrator
from insurance_poc.providers.embeddings import OfflineEmbedding, close_embedding, create_embedding
from insurance_poc.providers.llm import OfflineLLM, create_llm
from insurance_poc.rag.ingestion import Ingestion
from insurance_poc.rag.retrieval import Retriever

LOG = logging.getLogger(__name__)


def configure_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    logging.getLogger("insurance_poc").setLevel(settings.observability.log_level)


def initialize_application(
    settings: Settings | None = None, *, embedding=None, model=None, offline: bool = False
) -> ApplicationService:
    start = perf_counter()
    settings = settings or Settings()
    configure_logging(settings)
    with ExitStack() as failure:
        embedding = embedding or (
            OfflineEmbedding()
            if offline
            else create_embedding(settings.embedding, settings=settings)
        )
        failure.callback(close_embedding, embedding)
        ingestion = Ingestion(settings, embedding)
        failure.callback(ingestion.close)
        repository = ingestion.run()
        model = model or (OfflineLLM() if offline else create_llm(settings))
        failure.callback(model.close)
        config = settings.memory.long_term
        try:
            memory = (
                SQLiteMemory(config.database_path, config.max_retained_sessions)
                if config.enabled and config.provider == "sqlite"
                else InMemoryRepository(config.max_retained_sessions)
            )
        except (sqlite3.Error, OSError):
            raise ApplicationError(
                "Persistent memory is unavailable. Check the configured database."
            ) from None
        failure.callback(memory.close)
        ownership = ProfileLock(config.database_path.with_suffix(".profile.lock"))
        documents = {doc.id: doc for doc in ingestion.documents}
        retriever = Retriever(
            repository, embedding, documents, settings.retrieval, ingestion.report
        )
        policies = {doc.id: doc for doc in ingestion.policies}
        orchestrator = Orchestrator(settings, model, retriever, repository, policies)
        app = ApplicationService(
            settings, ingestion, embedding, model, memory, ownership, orchestrator
        )
        LOG.info(
            "startup duration_ms=%.2f fingerprint=%s source=%d indexed=%d vector=%s "
            "embedding=%s llm=%s model=%s dimensions=%d embedding_ms=%.2f "
            "ingestion=%s strategy=%s pdfs=%d pages=%d sections=%d source_fingerprint=%s",
            (perf_counter() - start) * 1000,
            ingestion.report.fingerprint,
            ingestion.report.source_count,
            ingestion.report.indexed_count,
            ingestion.report.vector_provider,
            embedding.provider,
            model.provider,
            model.model_name,
            ingestion.report.dimensions,
            ingestion.report.embedding_seconds * 1000,
            ingestion.report.ingestion_source,
            ingestion.report.chunking_strategy,
            ingestion.report.source_pdf_count,
            ingestion.report.extracted_page_count,
            ingestion.report.logical_section_count,
            ingestion.report.source_fingerprint,
        )
        failure.pop_all()
        return app
