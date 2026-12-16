"""Ephemeral cosine repositories with typed pre-ranking filters."""

from dataclasses import dataclass
from operator import eq, ge, gt, le, lt
from typing import Literal, Protocol
from uuid import uuid4

import numpy as np
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, model_validator

from insurance_poc.config import VectorStore
from insurance_poc.exceptions import IngestionError
from insurance_poc.providers.embeddings import unit_vectors
from insurance_poc.rag.dataset import NUMBERS, TYPE_CATEGORY

FieldName = Literal[
    "policy_type",
    "category_group",
    "term_years",
    "sum_assured_inr",
    "insurer_name",
    "insurer_code",
    "grace_days",
    "waiting_period_days",
    "freelook_days",
    "doc_id",
    "sample_exclusion",
]
Operator = Literal["eq", "gt", "gte", "lt", "lte"]
COMPARISONS = {"eq": eq, "gt": gt, "gte": ge, "lt": lt, "lte": le}


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    field: FieldName
    operator: Operator = "eq"
    value: str | int

    @model_validator(mode="after")
    def valid_filter(self):
        if self.field in NUMBERS:
            if type(self.value) is not int or self.value < NUMBERS[self.field]:
                raise ValueError("Numerical policy filters require a valid integer.")
        elif not isinstance(self.value, str) or not self.value.strip() or self.operator != "eq":
            raise ValueError("Text policy filters require a nonblank equality value.")
        if self.field == "policy_type" and self.value not in TYPE_CATEGORY:
            raise ValueError("Unknown policy type.")
        if self.field == "category_group" and self.value not in TYPE_CATEGORY.values():
            raise ValueError("Unknown insurance category.")
        return self

    def matches(self, document: Document) -> bool:
        actual = document.metadata.get(self.field)
        if self.field in NUMBERS and type(actual) is not int:
            return False
        return actual is not None and COMPARISONS[self.operator](actual, self.value)


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float


class VectorRepository(Protocol):
    provider: str

    def initialize(self) -> None: ...
    def add_documents(self, docs: list[Document], vectors) -> None: ...
    def get_by_ids(self, ids: list[str]) -> list[Document]: ...
    def search(self, vector, top_k: int) -> list[Hit]: ...
    def search_with_filters(self, vector, top_k: int, filters: tuple[Filter, ...]) -> list[Hit]: ...
    def count(self) -> int: ...
    def clear(self) -> None: ...
    def close(self) -> None: ...
    def capabilities(self) -> frozenset[str]: ...


class CosineRepository:
    def __init__(self, dimension: int):
        self.dimension = dimension

    def search(self, vector, top_k: int) -> list[Hit]:
        return self.search_with_filters(vector, top_k, ())

    def capabilities(self) -> frozenset[str]:
        return frozenset({"ephemeral", "cosine", "eq", "range", "compound"})

    def _validated(self, docs: list[Document], vectors):
        ids = [doc.id for doc in docs]
        if (
            not ids
            or any(not value for value in ids)
            or len(set(ids)) != len(ids)
            or len(ids) != len(vectors)
            or self.get_by_ids(ids)
        ):
            raise IngestionError("Vector write contains invalid or duplicate document IDs.")
        return ids, unit_vectors(vectors, self.dimension)


class ChromaRepository(CosineRepository):
    provider = "chroma"

    def __init__(self, dimension: int, collection_name: str):
        super().__init__(dimension)
        self.name = f"{collection_name[:40]}_{uuid4().hex}"
        self.client = None
        self.collection = None

    def initialize(self) -> None:
        import chromadb

        self.client = chromadb.EphemeralClient(
            settings=chromadb.Settings(anonymized_telemetry=False, is_persistent=False),
        )
        self.collection = self.client.create_collection(
            self.name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )

    def add_documents(self, docs, vectors) -> None:
        ids, matrix = self._validated(docs, vectors)
        self.collection.add(
            ids=ids,
            embeddings=matrix,
            documents=[doc.page_content for doc in docs],
            metadatas=[doc.metadata for doc in docs],
        )

    def get_by_ids(self, ids) -> list[Document]:
        if not ids:
            return []
        result = self.collection.get(ids=list(dict.fromkeys(ids)))
        docs = {
            key: Document(id=key, page_content=text, metadata=meta)
            for key, text, meta in zip(
                result["ids"],
                result["documents"],
                result["metadatas"],
                strict=True,
            )
        }
        return [docs[key] for key in ids if key in docs]

    def search_with_filters(self, vector, top_k, filters) -> list[Hit]:
        if top_k < 1 or not self.count():
            return []
        clauses = [{f.field: {f"${f.operator}": f.value}} for f in filters]
        where = {"$and": clauses} if len(clauses) > 1 else next(iter(clauses), None)
        result = self.collection.query(
            query_embeddings=unit_vectors([vector], self.dimension),
            n_results=self.count(),
            where=where,
        )
        hits = [
            Hit(Document(id=key, page_content=text, metadata=meta), _cosine(1 - distance))
            for key, text, meta, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
                strict=True,
            )
        ]
        return sorted(hits, key=lambda hit: (-hit.score, hit.document.id))[:top_k]

    def count(self) -> int:
        return self.collection.count()

    def clear(self) -> None:
        if self.count():
            self.collection.delete(ids=self.collection.get(include=[])["ids"])

    def close(self) -> None:
        if self.collection is not None:
            self.client.delete_collection(self.name)
            self.collection = self.client = None


class FaissRepository(CosineRepository):
    provider = "faiss"

    def initialize(self) -> None:
        import faiss

        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents: dict[str, Document] = {}

    def add_documents(self, docs, vectors) -> None:
        ids, matrix = self._validated(docs, vectors)
        self.index.add(matrix)
        self.documents.update(zip(ids, docs, strict=True))

    def get_by_ids(self, ids) -> list[Document]:
        return [self.documents[key] for key in ids if key in self.documents]

    def search_with_filters(self, vector, top_k, filters) -> list[Hit]:
        import faiss

        docs = list(self.documents.values())
        eligible = [i for i, doc in enumerate(docs) if all(f.matches(doc) for f in filters)]
        if top_k < 1 or not eligible:
            return []
        index = self.index
        if filters:
            index = faiss.IndexFlatIP(self.dimension)
            index.add(np.asarray([self.index.reconstruct(i) for i in eligible]))
        query = unit_vectors([vector], self.dimension)
        scores, positions = index.search(query, len(eligible))
        hits = [
            Hit(docs[eligible[position]], _cosine(score))
            for position, score in zip(positions[0], scores[0], strict=True)
        ]
        return sorted(hits, key=lambda hit: (-hit.score, hit.document.id))[:top_k]

    def count(self) -> int:
        return self.index.ntotal

    def clear(self) -> None:
        self.index.reset()
        self.documents.clear()

    def close(self) -> None:
        self.clear()


def _cosine(score):
    return round(min(1.0, max(-1.0, float(score))), 6)


def create_repository(config: VectorStore, dimension: int) -> VectorRepository:
    if config.provider == "chroma":
        return ChromaRepository(dimension, config.collection_name)
    return FaissRepository(dimension)
