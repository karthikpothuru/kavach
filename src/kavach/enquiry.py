"""Reuse the frozen catalogue, query rewrite, strict retrieval and grounding."""

from collections import OrderedDict
from dataclasses import replace
from threading import RLock

from pydantic import Field

from insurance_poc.config import Settings
from insurance_poc.conversation import Session
from insurance_poc.customer import CustomerFields
from insurance_poc.memory import Ticket
from insurance_poc.orchestrator import Orchestrator
from insurance_poc.providers.embeddings import OfflineEmbedding, close_embedding, create_embedding
from insurance_poc.providers.llm import OfflineLLM, create_llm
from insurance_poc.rag.ingestion import Ingestion
from insurance_poc.rag.requirements import PendingClarification, SearchRequirements
from insurance_poc.rag.retrieval import Retriever
from kavach.domain import BusinessError, Contract, Product, ProductId
from kavach.graph import Frame
from kavach.routing import Intent


class Citation(Contract):
    doc_id: ProductId
    uin: str
    insurer: str
    page_start: int | None = Field(None, ge=1)
    page_end: int | None = Field(None, ge=1)
    section: str | None = None


class EnquiryContext(Contract):
    requirements: SearchRequirements | None = None
    clarification: PendingClarification | None = None
    shown: tuple[ProductId, ...] = ()
    selected: ProductId | None = None


class Enquiry:
    def __init__(self, settings: Settings, *, offline: bool, embedding=None, model=None):
        self.embedding = embedding or (
            OfflineEmbedding()
            if offline
            else create_embedding(settings.embedding, settings=settings)
        )
        self.model = None
        self.ingestion = Ingestion(settings, self.embedding)
        try:
            vector = self.ingestion.run()
            self.model = model or (OfflineLLM() if offline else create_llm(settings, verify=True))
            docs = {doc.id: doc for doc in self.ingestion.documents}
            policies = {doc.id: doc for doc in self.ingestion.policies}
            self.policy_documents = policies
            finder = Retriever(
                vector, self.embedding, docs, settings.retrieval, self.ingestion.report
            )
            self.finder = finder
            self.orchestrator = Orchestrator(settings, self.model, finder, vector, policies)
            self.version = self.ingestion.report.source_fingerprint
            self.products = {
                doc_id: Product(
                    doc_id=doc_id,
                    version=self.version,
                    uin=doc.metadata["uin"],
                    insurer=doc.metadata["insurer_name"],
                    policy_type=doc.metadata["policy_type"],
                    term_years=doc.metadata["term_years"],
                    coverage=doc.metadata["sum_assured_inr"],
                    riders=("accidental-death",)
                    if doc.metadata["policy_type"] == "pure_term"
                    else (),
                )
                for doc_id, doc in policies.items()
            }
        except Exception:
            self.close()
            raise
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self.lock = RLock()

    def product(self, product_id: str, version: str | None = None) -> Product:
        key = product_id.upper()
        key = self.orchestrator.uin_to_id.get(key, key)
        product = self.products.get(key)
        if product is None or (version is not None and version != product.version):
            raise BusinessError("UNKNOWN_PRODUCT", "Choose a product from the current catalogue.")
        return product

    def answer(self, frame: Frame) -> dict:
        thread = frame["thread_id"]
        text = frame.get("text", "")
        with self.lock:
            session = self.sessions.get(thread)
            if session is None:
                session = Session(Ticket(thread, 0), profile=CustomerFields(country="India"))
                self.sessions[thread] = session
            self.sessions.move_to_end(thread)
            if len(self.sessions) > 100:
                self.sessions.popitem(last=False)
            reply = self.orchestrator.validate_input(text)
            if reply is None:
                # An independent comparison must not consume a pending catalogue clarification.
                enquiry_session = (
                    replace(session, clarification=None)
                    if frame.get("intent") == Intent.POLICY_COMPARE and session.clarification
                    else session
                )
                reply = self.orchestrator.handle(text, enquiry_session, anonymous=True)
            products = [self.product(doc_id) for doc_id in reply.policy_ids]
            citations = [
                Citation(doc_id=item.doc_id, uin=item.uin, insurer=item.insurer)
                for item in products
            ]
            if reply.pdf_quotes:
                citations = [
                    Citation(
                        doc_id=quote.doc_id,
                        uin=quote.uin,
                        insurer=self.product(quote.doc_id).insurer,
                        page_start=quote.page_start,
                        page_end=quote.page_end,
                        section=quote.section,
                    )
                    for quote in reply.pdf_quotes
                ]
            return {
                "text": reply.text,
                "products": [p.model_dump(mode="json") for p in products],
                "citations": [c.model_dump(mode="json") for c in citations],
                "selection": session.selected,
                "filters": [
                    f"{condition.field}:{condition.operator}"
                    for condition in session.requirements.filters()
                ]
                if session.requirements
                else [],
            }

    def context(self, thread: str) -> EnquiryContext:
        with self.lock:
            session = self.sessions.get(thread)
            if session is None:
                return EnquiryContext()
            return EnquiryContext(
                requirements=session.requirements,
                clarification=session.clarification,
                shown=session.shown,
                selected=session.selected,
            )

    def restore(self, thread: str, context: EnquiryContext) -> None:
        with self.lock:
            if thread not in self.sessions:
                self.sessions[thread] = Session(
                    Ticket(thread, 0),
                    profile=CustomerFields(country="India"),
                    requirements=context.requirements,
                    clarification=context.clarification,
                    shown=tuple(key for key in context.shown if key in self.products),
                    selected=context.selected if context.selected in self.products else None,
                )

    def frozen_wording(self, product: Product) -> list[dict]:
        found = self.product(product.doc_id, product.version)
        return [
            {
                "text": doc.page_content,
                "doc_id": found.doc_id,
                "uin": found.uin,
                "insurer": found.insurer,
                "source_file": doc.metadata.get("source_file"),
                "chunk_id": doc.metadata.get("chunk_id"),
                "page_start": doc.metadata.get("page_start"),
                "page_end": doc.metadata.get("page_end"),
                "section": doc.metadata.get("section_name"),
            }
            for doc in self.ingestion.documents
            if doc.metadata["doc_id"] == found.doc_id
        ]

    def close(self) -> None:
        self.ingestion.close()
        if self.model is not None:
            self.model.close()
        close_embedding(self.embedding)
