"""Search strictly, then relax only an explicitly flexible term."""

from dataclasses import dataclass
import logging
import re
from time import perf_counter

from langchain_core.documents import Document

from insurance_poc.config import Retrieval
from insurance_poc.exceptions import ProviderError
from insurance_poc.providers.embeddings import EmbeddingProvider, unit_vectors
from insurance_poc.providers.vector_store import Filter, Hit, VectorRepository
from insurance_poc.rag.requirements import SearchRequirements

LOG = logging.getLogger(__name__)
EVIDENCE_TOPICS = (
    (re.compile(r"\bexclusions?\b", re.I), "Exclusions", "original sample exclusion"),
    (re.compile(r"\backnowledge\w*\b", re.I), "Claim Settlement Process", "acknowledgement target"),
    (
        re.compile(r"\b(?:submit|file|lodge|send|where).*\bclaims?\b", re.I),
        "Claim Settlement Process",
        "submit the claim through",
    ),
)


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    tolerance: int = 0
    evidence: tuple[Document, ...] = ()


class Retriever:
    def __init__(
        self,
        repository: VectorRepository,
        embedding: EmbeddingProvider,
        documents: dict,
        config: Retrieval,
        index_metadata=None,
    ):
        self.repository = repository
        self.embedding = embedding
        self.documents = documents
        self.pdf = getattr(index_metadata, "ingestion_source", "csv") == "pdf"
        self.config = config
        self.index_metadata = index_metadata

    def search(self, requirements: SearchRequirements) -> SearchResult:
        vector = self._embed(requirements.semantic_query())
        strict = self._search(vector, requirements, 0)
        fallback = self.config.fallback
        if strict.hits or not (
            fallback.enabled and requirements.flexible_term and fallback.term_tolerance_years > 0
        ):
            return strict
        return self._search(vector, requirements, fallback.term_tolerance_years)

    def _embed(self, text):
        start = perf_counter()
        index = self.index_metadata
        if index and (self.embedding.provider, self.embedding.model) != (
            index.embedding_provider,
            index.embedding_model,
        ):
            raise ProviderError(
                "The query embedding model does not match the index. Rebuild the index."
            )
        vector = self.embedding.embed_query(text)
        if index:
            unit_vectors([vector], index.dimensions)
        LOG.info("query_embedding latency_ms=%.2f", (perf_counter() - start) * 1000)
        return vector

    def _search(self, vector, requirements, tolerance):
        if not self.pdf:
            hits = self._retrieve(vector, requirements, tolerance)
            return SearchResult(hits, tolerance if hits else 0)
        filters = requirements.filters(tolerance, self.documents)
        limit = self.config.top_k
        total = sum(
            all(condition.matches(doc) for condition in filters) for doc in self.documents.values()
        )
        candidates = min(limit * 3, total)
        expansions = 0
        start = perf_counter()
        while True:
            hits = self._pdf_hits(vector, candidates, filters)
            grouped = {}
            for hit in hits:
                grouped.setdefault(hit.document.metadata["doc_id"], []).append(hit)
            if len(grouped) >= limit or candidates >= total or not hits:
                break
            candidates = min(total, candidates * 2)
            expansions += 1
        groups = list(grouped.values())[:limit]
        evidence = tuple(
            group[rank].document for rank in range(3) for group in groups if rank < len(group)
        )
        LOG.info(
            "pdf_retrieval eligible_chunks=%d candidate_chunks=%d policies=%d expansions=%d evidence=%d "
            "latency_ms=%.2f",
            total,
            len(hits),
            len(groups),
            expansions,
            len(evidence),
            (perf_counter() - start) * 1000,
        )
        return SearchResult([group[0] for group in groups], tolerance if groups else 0, evidence)

    def _pdf_hits(self, vector, limit, filters):
        hits = self.repository.search_with_filters(vector, limit, filters)
        valid, _ = self._validate_candidates(hits, filters)
        threshold = self.config.relevance_threshold
        return [hit for hit in valid if threshold is None or hit.score >= threshold]

    def ranked_evidence(
        self, text: str, filters: tuple[Filter, ...] = (), limit: int = 6
    ) -> list[Hit]:
        return self._pdf_hits(self._embed(text), limit, filters)

    def policy_evidence(self, text: str, ids: tuple[str, ...]) -> list[Document]:
        vector = self._embed(text)
        topics = [
            (section, phrase)
            for pattern, section, phrase in EVIDENCE_TOPICS
            if pattern.search(text)
        ]
        focused = topics and (len(ids) > 1 or len(topics) > 1)
        limit = self.repository.count() if focused else 6
        groups = []
        for doc_id in ids:
            hits = self._pdf_hits(vector, limit, (Filter(field="doc_id", value=doc_id),))
            leading = []
            if focused:
                for section, phrase in topics:
                    matching = [
                        hit
                        for hit in hits
                        if phrase in " ".join(hit.document.page_content.casefold().split())
                    ]
                    if matching:
                        chosen = next(
                            (
                                hit
                                for hit in matching
                                if hit.document.metadata.get("section_name") == section
                            ),
                            matching[0],
                        )
                        if chosen not in leading:
                            leading.append(chosen)
            groups.append(leading + [hit for hit in hits if hit not in leading])
        return [group[rank].document for rank in range(6) for group in groups if rank < len(group)]

    def _retrieve(self, vector, requirements, tolerance) -> list[Hit]:
        start = perf_counter()
        filters = requirements.filters(tolerance, self.documents)
        LOG.info("metadata_filter_construction latency_ms=%.2f", (perf_counter() - start) * 1000)
        start = perf_counter()
        hits = self.repository.search_with_filters(vector, self.config.top_k, filters)
        LOG.info("filtered_vector_search latency_ms=%.2f", (perf_counter() - start) * 1000)
        eligible, rejected = self._validate_candidates(hits, filters)
        if (
            rejected
            and len(eligible) < self.config.top_k
            and self.repository.count() > self.config.top_k
        ):
            # Recover once with the same pre-ranking filters if invalid candidates occupied slots.
            wider = self.repository.search_with_filters(vector, self.repository.count(), filters)
            recovered, _ = self._validate_candidates(wider, filters)
            merged = {hit.document.id: hit for hit in (*eligible, *recovered)}
            eligible = sorted(merged.values(), key=lambda hit: (-hit.score, hit.document.id))
        threshold = self.config.relevance_threshold
        return [hit for hit in eligible if threshold is None or hit.score >= threshold][
            : self.config.top_k
        ]

    def _validate_candidates(self, hits, filters):
        valid = []
        rejected = 0
        for hit in hits:
            authoritative = self.documents.get(hit.document.id)
            if (
                authoritative is None
                or authoritative != hit.document
                or not all(condition.matches(authoritative) for condition in filters)
            ):
                rejected += 1
                continue
            valid.append(hit)
        if rejected:
            LOG.warning("guardrail category=retrieval_constraint rejected=%d", rejected)
        return valid, rejected
